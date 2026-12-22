"""ASGI cockpit; all adapter access is serialized by the controller lock."""

import asyncio
import anyio
import base64
import inspect
import logging
import math
import os
import tempfile
import time
from collections import deque

try:
    import cv2
except ImportError:
    cv2 = None
from .config_loader import load_model_configs, validate_eval_config
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from PIL import Image
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, FileResponse
from starlette.routing import Route, WebSocketRoute, Mount
from starlette.staticfiles import StaticFiles
from .adapters.remote_client import WorkerClientAdapter
from .api_keys import scrub
from .action_validation import validate_pad, validate_robot_srl, validate_screen_action
from .motion_status import MotionHistory
from .observation import robot_packet, execution_feedback
from .adapters.registry import create_adapter, list_benchmarks
from .compositor import CockpitLayout, resolve_cockpit_click, render_cockpit_composite

STATIC = Path(__file__).with_name("static")
_GESTURES = ("click_steer", "double_pick", "drag_move", "drag_pick_place")
_COMMANDS = (*_GESTURES, "polar_step", "srl", "action")
_ROTATIONS = {f"{axis}_{sign}" for axis in ("yaw", "pitch", "roll") for sign in ("plus", "minus")}
_ROBOT_ACTIONS = {
    "set_arm",
    "set_scale",
    "disarm",
    "e_hold",
    "up",
    "down",
    "toggle_grip",
    "grasp",
    "grasp_lift",
    "open",
    "close",
    "release",
    "home",
    "ready",
    "retract",
    *_ROTATIONS,
}
_SETTINGS = (
    "arm",
    "disarm",
    "toggle_arm",
    "dry_run",
    "toggle_dry_run",
    "e_hold",
    "toggle_e_hold",
    "toggle_click_steer",
    "set_arm",
    "set_scale",
    "reset",
)


def serial(x):
    return x.to_dict() if hasattr(x, "to_dict") else x


def jpeg(frame, quality=78):
    if cv2 is not None:
        ok, encoded = cv2.imencode(".jpg", frame.rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            return encoded.tobytes()
    out = BytesIO()
    Image.fromarray(frame.rgb).save(out, format="JPEG", quality=quality)
    return out.getvalue()


def _frames_for_display(adapter, need_arrays=False):
    if not need_arrays:
        try:
            return adapter.get_frames(include_arrays=False)
        except TypeError:
            pass
    return adapter.get_frames()


class CockpitController:
    def __init__(self, adapter, *, realtime=True):
        self.adapter = adapter
        self.lock = asyncio.Lock()
        self.motions = MotionHistory()
        self.layout = CockpitLayout()
        self.subscribers = set()
        self.pose_subscribers = set()
        self._serial = 0
        self._benchmarks = list_benchmarks()
        self._models = load_model_configs()
        self._missed_frames = 0
        self._pad_stream = None
        self._pad_next = None
        self._pad_replaced = 0
        adapter.set_realtime_stream(realtime)
        self._sink_ticking = False
        self.tick_completed = False
        self._active_hz = None
        self._latest_jpegs: dict[str, bytes] = {}
        self._frame_seq = 0
        self._video_waiters: dict[str, set[asyncio.Event]] = {}
        self._srl_batches = 0
        self._timings = {key: deque(maxlen=90) for key in ("tick_ms", "render_ms", "encode_ms")}
        self._frame_times = deque(maxlen=90)
        self.last_error = None
        self.last_click_result = None
        self.last_pick_feedback = None
        self.eval_task = None
        self.eval_state = dict(status="idle", progress="", summary=None, leaderboard_md="", error=None)
        self.agent_runner = None
        self.agent_task = None
        self.agent_state = dict(
            status="idle", provider="", task_prompt="", last_cursor_xy=None, last_click_xy=None, action_log=[]
        )

    def camera_shapes(self, state=None, frames=None):
        """Map screen hits to the calibrated crop, even with a smaller display stream."""
        state = state or self.adapter.get_robot_state()
        if shapes := state.meta.get("camera_shapes"):
            return shapes
        views = frames if frames is not None else _frames_for_display(self.adapter)
        return {name: view.rgb.shape[:2] for name, view in views.items()}

    def _sample_options(self, robot_view=True):
        # An operator subscriber still needs the scored presentation packet.
        if robot_view and not self.subscribers and getattr(self.adapter, "robot_state_rpc", False):
            return {"robot_view": True}
        return {}

    async def motion_async(self, command, arguments, *, robot_view=False):
        if not getattr(self.adapter, "pose_stream", False):
            return self.motion(command, arguments, robot_view=robot_view)
        watching = bool(self.subscribers or any(self._video_waiters.values()))
        sample = await self._worker_call(
            self.adapter.command_sample, command, arguments, images=watching, **self._sample_options(robot_view)
        )
        return self.motion(command, arguments, sample=sample)

    def robot_motion(self, command, arguments):
        return self.motion(command, arguments, robot_view=True)

    def motion(self, command, arguments, *, sample=None, robot_view=False):
        """Issue one gesture and reuse its measured post-command state."""
        a = self.adapter
        click = command == "click_steer"
        if getattr(a, "bundled_commands", False):
            if sample is None:
                watching = bool(self.subscribers or any(self._video_waiters.values()))
                sample = a.command_sample(command, arguments, images=watching, **self._sample_options(robot_view))
            result, start_step = sample["result"], sample["start_step"]
        else:
            start_step = a.get_robot_state().step_index if click else None
            result = serial(getattr(a, command)(**arguments))
        if click:
            self.track_click(result, start_step, sample["state"] if sample else None)
        else:
            self.last_click_result = None
        return result, sample

    def track_click(self, result, start_step, state=None):
        """Report measured tool error independently of the planner's IK estimate."""
        self.last_click_result = result
        if result.get("ok") and not result.get("dry_run"):
            if state is None:
                state = self.adapter.get_robot_state()
            if state.meta.get("control_source") == "rgbd":
                result.update(arm=state.active_arm, motion_pending=True, start_step=start_step)

    def _update_click(self, state, rtc):
        r = self.last_click_result
        if not r or not r.get("motion_pending"):
            return
        if r["arm"] not in state.arms or state.last_command != "click":
            self.last_click_result = None
            return
        tracking = state.meta.get("tracking")
        if tracking and tracking["arm"] == r["arm"]:
            surface = state.target_world_pos[r["arm"]]
            r.setdefault("initial_target_m", r["world_target_m"])
            r["world_target_m"] = list(surface)
            r["tracking"] = tracking
            for i in (0, 1):
                r["requested_delta_m"][i] = surface[i] - r["eef_before_m"][i]
        actual = [float(v) for v in state.arms[r["arm"]].eef_pos]
        delta = [v - origin for v, origin in zip(actual, r["eef_before_m"])]
        error = [wanted - moved for wanted, moved in zip(r["requested_delta_m"], delta)]
        r.update(
            eef_after_m=actual,
            applied_delta_m=delta,
            remaining_delta_m=error,
            goal_error_m=math.hypot(*error),
            motion_pending=bool(rtc["queue_depth"]),
            steps_executed=state.step_index - r["start_step"],
        )

    def check_motion_timeout(self):
        # Call between control ticks and on return from a blocking worker.
        # No other coroutine can safely pre-empt its in-flight RPC.
        if self.motions.expire():
            self.stop_pad()
            self.adapter.set_e_hold(True)
            return True
        return False

    def _fail_motion(self, motion_id, exc):
        current = motion_id is not None and motion_id == self.motions.active
        receipt = self.motions.fail(motion_id, exc)
        if current:
            self.stop_pad()
            try:
                if receipt["status"] in ("timeout", "interrupted") or self.adapter.rtc_status()["queue_depth"]:
                    self.adapter.set_e_hold(True)
            except Exception:
                logging.getLogger(__name__).exception("Could not confirm motion stop")
        return receipt

    def _motion_status(self, state, rtc, ack):
        if ack is not None:
            motion_id, result = ack
            return self.motions.ack(motion_id, result, rtc, state=state)
        return self.motions.observe(rtc, state)

    def feedback(self, sample=None, *, ack=None):
        rtc = sample["rtc"] if sample else self.adapter.rtc_status()
        state = sample["state"] if sample else self.adapter.get_robot_state()
        self._update_click(state, rtc)
        return dict(
            state=state, rtc=rtc, motion=self._motion_status(state, rtc, ack), last_click_result=self.last_click_result
        )

    def snapshot(self, sample=None, *, ack=None):
        from .api_keys import provider_status_catalog

        rtc = sample["rtc"] if sample else self.adapter.rtc_status()
        state = sample["state"] if sample else self.adapter.get_state()
        self._update_click(state, rtc)
        self._serial += 1
        return dict(
            serial=self._serial,
            motion=self._motion_status(state, rtc, ack),
            perf=self.perf_snapshot(),
            rtc=rtc,
            providers=provider_status_catalog(),
            state=state.to_dict(),
            layout=self.layout.to_dict(),
            agent=dict(self.agent_state, gesture=getattr(self.adapter, "_last_visual_gesture", None)),
            benchmarks=self._benchmarks,
            models=self._models,
            last_click_result=self.last_click_result,
            last_pick_feedback=self.last_pick_feedback,
        )

    async def run_matrix(self, config):
        from .eval_runner import run_eval_matrix

        try:
            try:
                output = Path("runs/cockpit_eval")
                output.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryFile(dir=output):
                    pass
            except OSError:
                output = Path(tempfile.mkdtemp(prefix="cockpit_eval_"))
            completed = 0

            def progress(cell):
                nonlocal completed
                completed += 1
                self.eval_state["progress"] = f"{completed}/{len(config['benchmarks'])} · {cell['benchmark']} complete"

            result = await run_eval_matrix(config, record_dir=output, on_progress=progress)
            self.eval_state.update(status="done", summary=result, leaderboard_md=result["leaderboard"])
        except asyncio.CancelledError:
            self.eval_state.update(status="idle", progress="Stopped")
            raise
        except Exception as exc:
            self.eval_state.update(status="error", error=scrub(str(exc)))

    def perf_snapshot(self):
        now = time.perf_counter()
        stamps = [t for t in self._frame_times if now - t <= 3]
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
        return dict(
            fps=round(fps, 2),
            **{k: round(sum(v) / len(v), 2) if v else 0.0 for k, v in self._timings.items()},
            srl_batches=self._srl_batches,
            replaced_packets=self._missed_frames,
            pad_buffered=self._pad_next is not None,
            pad_replaced=self._pad_replaced,
            bundled_stream=getattr(self.adapter, "bundled_stream", False),
            bundled_commands=getattr(self.adapter, "bundled_commands", False),
            video_streams=sum(map(len, self._video_waiters.values())),
            pose_stream=bool(getattr(self.adapter, "pose_stream", False)),
        )

    def publish_frames(self, frames):
        started = time.perf_counter()
        self._latest_jpegs = {cam: jpeg(frame) for cam, frame in frames.items()}
        self._timings["encode_ms"].append((time.perf_counter() - started) * 1000)
        self._notify_video()

    def _notify_video(self):
        self._frame_seq += 1
        self._frame_times.append(time.perf_counter())
        for cam in self._latest_jpegs:
            for event in self._video_waiters.get(cam, ()):
                event.set()

    def stop_pad(self):
        self._pad_stream = self._pad_next = None

    def stream_pad(self, *args, **kwargs):
        command = self._prepare_pad(*args, **kwargs)
        if isinstance(command, dict):
            return command
        return self.adapter.polar_step(*command)

    def _prepare_pad(self, event, stream_id, pad=None, x_norm=0.0, y_norm=0.0):
        """Reserve at most one fresh follow-up jog. Never enqueue a history of repeats."""
        if not isinstance(stream_id, str) or not 0 < len(stream_id) <= 80:
            raise ValueError("Invalid pad stream ID")
        if event != "start" and (self._pad_stream is None or self._pad_stream[0] != stream_id):
            return {"ok": False, "reason": "inactive"}
        if event == "stop":
            self.stop_pad()
            return {"ok": True}
        if event not in ("start", "update") or pad not in ("reach_lateral", "elevation_yaw"):
            raise ValueError("Invalid pad stream")
        if not all(math.isfinite(v) and -1 <= v <= 1 for v in (x_norm, y_norm)):
            raise ValueError("Invalid pad coordinates")
        if self._sink_ticking or self.agent_state["status"] == "running":
            self.stop_pad()
            return {"ok": False, "reason": "agent_active"}
        if event == "start":
            self.stop_pad()
            state = self.adapter.get_robot_state()
            if state.e_hold or state.dry_run or not state.armed or self.adapter.rtc_status()["queue_depth"]:
                return {"ok": False, "reason": "busy_or_disabled"}
            self._pad_stream = (stream_id, state.benchmark, pad)
            self.last_click_result = None
        elif self._pad_stream[2] != pad:
            raise ValueError("Pad changed within stream")
        if event == "update" and self._pad_stream[1] != "libero":
            # Finish accepted joint paths. Keep only the newest direction
            # while they run; a release cancels this unexecuted sample.
            self._pad_replaced += int(self._pad_next is not None)
            self._pad_next = (time.monotonic() + 0.25, (pad, x_norm, y_norm))
            return {"ok": True, "buffered": True}
        return pad, x_norm, y_norm

    def _take_pad(self, state=None):
        deadline, args = self._pad_next
        self._pad_next = None
        if self._pad_stream is None or self._sink_ticking or self.agent_state["status"] == "running":
            return None
        state = state or self.adapter.get_robot_state()
        if state.e_hold or state.dry_run or not state.armed or time.monotonic() >= deadline:
            return None
        return args

    def tick_interval(self):
        """The worker advertises its pacing limit while a motion is active."""
        if self._active_hz is not None:
            return 1 / self._active_hz
        return 0.05 if isinstance(self.adapter, WorkerClientAdapter) else 0.033

    def _streaming_worker(self):
        return bool(self.subscribers or self.pose_subscribers or any(self._video_waiters.values())) and getattr(
            self.adapter, "bundled_stream", False
        )

    def _pose_update(self, adapter, pose):
        if adapter is not self.adapter:
            return
        for queue in self.pose_subscribers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(pose)

    async def _worker_call(self, fn, *args, **kwargs):
        # Keep the controller lock across cancellation. Only the stdio reader
        # touches the pipe. All queue mutations run on the ASGI event loop.
        adapter = self.adapter
        stream = bool(self.pose_subscribers) and getattr(adapter, "pose_stream", False)
        if stream:
            loop = asyncio.get_running_loop()
            adapter.transport.on_pose = lambda pose: loop.call_soon_threadsafe(self._pose_update, adapter, pose)
        job = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
        try:
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            await asyncio.gather(job, return_exceptions=True)
            raise
        finally:
            if stream:
                adapter.transport.on_pose = None

    async def advance_async(self, *, idle=False, final=False, display=True):
        """Let pending WebSocket writes run while the isolated worker renders."""
        if self.check_motion_timeout():
            if display and self.subscribers:
                self._publish()
            return False
        if display and self._streaming_worker():
            kwargs = self._sample_options()
            if (
                self.pose_subscribers
                and not (self.subscribers or any(self._video_waiters.values()))
                and getattr(self.adapter, "pose_stream", False)
            ):
                kwargs["images"] = False
            sample = await self._worker_call(self.adapter.stream_tick, idle=idle, final=final, **kwargs)
            if self._pad_next and not self._sink_ticking and getattr(self.adapter, "pose_stream", False):
                status = sample.get("rtc") or self.adapter.rtc_status()
                if not status["queue_depth"] and (args := self._take_pad(sample.get("state"))):
                    if sample["stepped"]:
                        self._publish(sample)
                    _, sample = await self.motion_async("polar_step", dict(zip(("pad", "x_norm", "y_norm"), args)))
                    return self._finish_tick(True, sample, final, display)
            return self._finish_tick(sample["stepped"], sample, final, display)
        return self.advance(idle=idle, final=final, display=display)

    def advance(self, *, idle=False, final=False, display=True):
        """Step under the controller lock. Never wait on a browser to finish drawing."""
        started = time.perf_counter()
        sample = None
        if display and self._streaming_worker():
            sample = self.adapter.stream_tick(idle=idle, final=final, **self._sample_options())
            stepped = sample["stepped"]
        else:
            stepped = self.adapter.step_rtc_tick()
            if idle and not stepped:
                stepped = self.adapter.step_idle_physics()
            self._timings["tick_ms"].append((time.perf_counter() - started) * 1000)
        return self._finish_tick(stepped, sample, final, display)

    def _finish_tick(self, stepped, sample, final, display):
        if sample is not None:
            self._timings["tick_ms"].append(sample["tick_ms"])
        if self._pad_next and not self._sink_ticking:
            status = sample["rtc"] if sample and "rtc" in sample else self.adapter.rtc_status()
            if not status["queue_depth"] and (args := self._take_pad()):
                self.adapter.polar_step(*args)
                stepped, sample = True, None
        # A worker can deliver the measured endpoint on the last moving tick.
        # Only request a trailing sample if completion was not already published.
        self.tick_completed = bool(sample and "rtc" in sample and not sample["rtc"]["queue_depth"])
        if self.check_motion_timeout():
            sample = None
        elif self.motions.active:
            if sample and "rtc" in sample:
                self.motions.observe(sample["rtc"], sample.get("state"))
            elif not stepped or not isinstance(self.adapter, WorkerClientAdapter):
                # A headless worker already signals a drained queue with an
                # idle tick. Do not add a second RPC to every control step.
                self.motions.observe(self.adapter.rtc_status())
        if display and (stepped or final):
            self._publish(sample)
        return stepped

    def _publish(self, sample=None, *, response=False, robot_view=False, ack=None):
        """Share a single state and camera sample across all display consumers."""
        watching = bool(self.subscribers or any(self._video_waiters.values()))
        if watching and (sample is None or "images" not in sample) and getattr(self.adapter, "bundled_stream", False):
            sample = self.adapter.stream_tick(advance=False, **self._sample_options(robot_view or not response))
        self._active_hz = None
        if sample is not None and sample["rtc"]["queue_depth"]:
            rtc = sample["rtc"]
            if rtc.get("mode") in ("joint_plan", "ik") and 20 < rtc.get("hz", 0) <= 60:
                self._active_hz = rtc["hz"]
        if not watching:
            self._latest_jpegs.clear()
        elif sample is not None:
            self._latest_jpegs = sample["images"]
            for name in ("render_ms", "encode_ms"):
                self._timings[name].append(sample[name])
            self._notify_video()
        else:
            started = time.perf_counter()
            frames = _frames_for_display(self.adapter)
            self._timings["render_ms"].append((time.perf_counter() - started) * 1000)
            self.publish_frames(frames)
        if not (response or self.subscribers or self.last_click_result):
            return
        if not self.subscribers and (robot_view or not response):
            return self.feedback(sample, ack=ack)
        payload = self.snapshot(sample, ack=ack)
        if self.subscribers:
            packet = dict(payload, type="state")
            if not any(self._video_waiters.values()):
                packet.update(
                    type="frame", frames={k: base64.b64encode(f).decode() for k, f in self._latest_jpegs.items()}
                )
            for queue in self.subscribers:
                if queue.full():
                    queue.get_nowait()
                    self._missed_frames += 1
                queue.put_nowait(packet)
        return payload

    async def broadcast(self):
        async with self.lock:
            self._publish()

    def execute_srl(self, command):
        # Native SRL queues callbacks. Never leave an unexecuted batch behind
        # a hold, waiting to run after the operator re-enables the controller.
        state = self.adapter.get_robot_state()
        if state.e_hold or state.dry_run or not state.armed:
            return {"ok": False, "steps": 0, "executed": []}
        return self.adapter.execute_srl(command)

    @staticmethod
    def validate_robot_action(action, value=None):
        if not isinstance(action, str) or action not in _ROBOT_ACTIONS:
            raise ValueError("Unknown action or operator-only control")
        if action == "e_hold" and value is not None and value is not True:
            raise ValueError("This control requires an operator")

    def robot_action(self, action, value=None):
        """Keep control of arming, hold release and dry run with the operator."""
        self.validate_robot_action(action, value)
        return self.action(action, value)

    def action(self, action, value=None):
        self.stop_pad()
        a = self.adapter
        if action == "e_hold" and (value is True or value is None):
            # A missing camera or encoder reading must never prevent a stop.
            a.set_e_hold(True)
            self.motions.interrupt()
            return {"ok": True}
        s = a.get_robot_state()
        if action == "toggle_grip":
            side = s.active_arm if s.active_arm in s.arms else "right"
            # A wide payload can keep the fingers far above 50% even after closing.
            intent = s.meta.get("grip_commands", {}).get(side)
            closed = intent == "closed" if intent else s.arms[side].gripper_open < 0.95
            action = "open" if closed else "close"
        if action == "reset":
            self.motions.interrupt()
            a._last_visual_gesture = None
            self.agent_state.update(last_srl="", last_cursor_xy=None, last_click_xy=None)
            if self.agent_state["status"] != "running":
                self.agent_state.update(status="idle", error="")
            self.last_pick_feedback = None
            self.last_click_result = None
        setters = {
            "arm": ("armed", True),
            "disarm": ("armed", False),
            "toggle_arm": ("armed", not s.armed),
            "dry_run": ("dry_run", True if value is None else value),
            "toggle_dry_run": ("dry_run", not s.dry_run),
            "e_hold": ("e_hold", True if value is None else value),
            "toggle_e_hold": ("e_hold", not s.e_hold),
            "toggle_click_steer": ("click_to_steer", not s.click_to_steer),
            "set_arm": ("active_arm", value),
            "set_scale": ("step_scale", value),
        }
        if action in setters:
            key, v = setters[action]
            if (key == "armed" and not v) or (key == "dry_run" and v):
                if self.motions.active or a.rtc_status()["queue_depth"]:
                    # Pausing the tick alone would leave stale commands queued
                    # for the next operator re-arm.
                    a.set_e_hold(True)
                    self.motions.interrupt()
            getattr(a, "set_" + key)(v)
            if key == "e_hold" and v:
                self.motions.interrupt()
            return {"ok": True}
        self.last_click_result = None
        if action in ("up", "down"):
            return a.polar_step("elevation_yaw", 0, 1 if action == "up" else -1)
        if action in _ROTATIONS:
            axis, sign = action.split("_")
            angle = 1 if s.step_scale == "micro" else 5
            return a.delta_move(**{"d" + axis + "_deg": angle if sign == "plus" else -angle})
        return a.execute_macro(action)

    async def run_agent(self, data):
        try:
            result = self.agent_runner(self, **data)
            if inspect.isawaitable(result):
                result = await result
            if getattr(result, "status", None) == "error":
                self.agent_state.update(status="error", error=scrub(str(getattr(result, "summary", "Agent error"))))
            else:
                self.agent_state["status"] = "done"
        except asyncio.CancelledError:
            self.agent_state["status"] = "idle"
            raise
        except Exception as exc:
            self.agent_state.update(status="error", error=scrub(str(exc)))
        finally:
            await self.broadcast()


def create_cockpit_app(adapter=None, benchmark="robodojo", task=None, backend="real", sim_python=None, remote_url=None):
    c = CockpitController(adapter or create_adapter(benchmark, task, backend, sim_python, remote_url))
    from .skydive_bridge import run_sim_autopilot

    c.agent_runner = run_sim_autopilot

    live_physics = os.getenv("ANYRUA_LIVE_PHYSICS") == "1"

    async def ticker():
        was_moving = False
        while True:
            started = asyncio.get_running_loop().time()
            async with c.lock:
                try:
                    if not c._sink_ticking:
                        stepped = await c.advance_async(
                            idle=live_physics and c.agent_state["status"] == "running", final=was_moving
                        )
                        was_moving = stepped and not c.tick_completed
                        source = getattr(c, "frame_source", None)
                        if stepped and source is not None and (source.record or live_physics):
                            source.refresh(c.agent_state["last_cursor_xy"], c.agent_state["last_click_xy"])
                    else:
                        was_moving = False
                except Exception as exc:
                    c.stop_pad()
                    if c.motions.active:
                        c._fail_motion(c.motions.active, exc)
                        if c.subscribers:
                            try:
                                c._publish()
                            except Exception:
                                logging.getLogger(__name__).exception("Could not publish failed motion")
                    c.last_error = str(exc)
                    logging.getLogger(__name__).exception("RTC tick failed")
                    was_moving = False
            await asyncio.sleep(
                max(
                    0,
                    c.tick_interval() - (asyncio.get_running_loop().time() - started),
                )
            )

    @asynccontextmanager
    async def lifespan(app):
        c.adapter._streaming_rtc = True
        t = asyncio.create_task(ticker())
        try:
            yield
        finally:
            t.cancel()
            if c.eval_task:
                c.eval_task.cancel()
            if c.agent_task:
                c.agent_task.cancel()
            await asyncio.gather(
                t,
                *([c.eval_task] if c.eval_task else []),
                *([c.agent_task] if c.agent_task else []),
                return_exceptions=True,
            )
            c.adapter.close()

    from .api_keys import (
        provider_status_catalog,
        set_runtime_credential,
        clear_runtime_credential,
        test_provider_connection,
        normalize_vendor,
    )

    def same_origin(connection):
        # Local scripts have no Origin. Browsers must use the cockpit's host.
        origin = connection.headers.get("origin")
        scheme = "https" if connection.url.scheme in ("https", "wss") else "http"
        return origin is None or origin == f"{scheme}://{connection.headers.get('host')}"

    async def execute_command(command, data, robot_view):
        """Accept, dispatch once and attach the same receipt used by polling."""
        motion_id = None
        try:
            if_idle = data.pop("if_idle", False)
            timeout_s = data.pop("timeout_s", 60)
            action = data.get("action") if command == "action" else None
            setting = action in _SETTINGS
            stopping = action in ("e_hold", "disarm", "toggle_e_hold")
            if type(if_idle) is not bool:
                raise ValueError("if_idle must be a boolean")
            if not stopping:
                c.check_motion_timeout()
            if not stopping and (
                (if_idle and (c.motions.active or c.adapter.rtc_status()["queue_depth"]))
                or (robot_view and (c._sink_ticking or c.agent_state["status"] == "running"))
            ):
                return JSONResponse({"error": "Controller busy", "motion": c.motions.busy()}, 409)
            if command in _GESTURES:
                validate_screen_action(command, data, c.camera_shapes())
            elif command == "polar_step":
                validate_pad(data)
            elif robot_view and command == "srl":
                validate_robot_srl(data["command"], c.camera_shapes)
            elif robot_view and command == "action":
                c.validate_robot_action(**data)
            c.stop_pad()
            previous = c.motions.active
            if not setting:
                motion_id = c.motions.begin(timeout_s)
            sample = None
            if command == "action":
                result = c.action(**data)
            elif command == "srl":
                c.last_click_result = None
                c._srl_batches += 1
                result = c.execute_srl(**data)
            else:
                result, sample = await c.motion_async(command, data, robot_view=robot_view)
            c.agent_state["action_log"] = (c.agent_state["action_log"] + ["/api/" + command])[-30:]
            if c.check_motion_timeout():
                sample = None  # discard any reading captured before the hold
            ack = (motion_id, result) if motion_id else None
            payload = c._publish(sample, response=True, robot_view=robot_view, ack=ack)
            if setting:
                # A setting change while the arm is moving does not replace
                # its trajectory. A stop returns the interrupted receipt.
                payload["motion"] = (
                    c.motions.get(previous) if previous and previous != c.motions.active else c.motions.control()
                )
            payload["results" if command == "srl" else "result"] = result
            return JSONResponse(robot_packet(payload) if robot_view else payload)
        except asyncio.CancelledError as exc:
            if motion_id:
                c._fail_motion(motion_id, exc)
            raise
        except Exception as exc:
            receipt = c._fail_motion(motion_id, exc)
            error = "Robot command failed. Check current feedback before retrying." if robot_view else scrub(str(exc))
            return JSONResponse({"error": error, "motion": receipt}, 400)

    async def endpoint(request):
        if not same_origin(request):
            return JSONResponse({"error": "Cross-origin request refused"}, 403)
        path = request.url.path
        # Model clients can use this namespace for both reads and action
        # replies. The original cockpit is the operator and evaluation API.
        robot_view = path.startswith("/api/observation/") or path == "/api/observation"
        if request.method == "GET" and path.startswith("/api/observation/motion/"):
            # Immutable receipts need no robot read, score query or rendering.
            async with c.lock:
                motion = c.motions.get(path.removeprefix("/api/observation/motion/"))
                if motion is None:
                    return JSONResponse({"error": "Unknown motion"}, 404)
                return JSONResponse({"motion": motion}, headers={"Cache-Control": "no-store"})
        if robot_view and not (request.method == "GET" and path == "/api/observation"):
            command = path.removeprefix("/api/observation/")
            if request.method != "POST" or command not in _COMMANDS:
                return JSONResponse({"error": "Unknown robot command"}, 404)
            path = "/api/" + command
        data = {}
        if path == "/":
            return FileResponse(STATIC / "cockpit.html")
        try:
            # A slow uploader must not hold the motion lock, delay the RTC
            # deadline or block a separate emergency hold request.
            if request.method == "POST":
                if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                    return JSONResponse({"error": "Expected JSON"}, 415)
                data = await request.json()
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
            async with c.lock:
                if request.method == "GET":
                    if robot_view:
                        return JSONResponse(robot_packet(c.feedback()), headers={"Cache-Control": "no-store"})
                    if path == "/api/perf":
                        return JSONResponse(c.perf_snapshot())
                    if path == "/api/providers":
                        return JSONResponse(dict(providers=provider_status_catalog()))
                    if path == "/api/eval/status":
                        return JSONResponse(c.eval_state)
                    if path == "/api/layout":
                        return JSONResponse(c.layout.to_dict())
                    if path == "/api/state":
                        return JSONResponse(c.snapshot())
                    name = request.path_params["camera"]
                    state = c.adapter.get_state() if name == "composite" else None
                    frames = _frames_for_display(
                        c.adapter, need_arrays=bool(state.show_segmentation) if state is not None else False
                    )
                    if name != "composite" and name not in frames:
                        return JSONResponse({"error": "Unknown camera"}, 404)
                    data = (
                        render_cockpit_composite(
                            state, frames, c.layout, c.agent_state["last_cursor_xy"], c.agent_state["last_click_xy"]
                        )
                        if name == "composite"
                        else jpeg(frames[name])
                    )
                    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
                result = sample = None
                a = c.adapter
                if path == "/api/polar_step" and "event" in data:
                    command = c._prepare_pad(**data)
                    if isinstance(command, dict):
                        return JSONResponse({"result": execution_feedback(command) if robot_view else command})
                    result, sample = await c.motion_async(
                        "polar_step", dict(zip(("pad", "x_norm", "y_norm"), command)), robot_view=robot_view
                    )
                    payload = c._publish(sample, response=True, robot_view=robot_view)
                    # Stream events acknowledge a single input sample. Do not
                    # misattribute an earlier discrete motion to a pad event.
                    payload.pop("motion", None)
                    payload["result"] = result
                    return JSONResponse(robot_packet(payload) if robot_view else payload)
                if not path.startswith("/api/providers/") and path[5:] not in _COMMANDS:
                    c.stop_pad()
                if path == "/api/providers/test":
                    return JSONResponse(
                        await test_provider_connection(data["provider"], data.get("api_key"), data.get("base_url"))
                    )
                if path in ("/api/providers/configure", "/api/providers/clear"):
                    vendor = normalize_vendor(data["vendor"])
                    if path.endswith("/clear"):
                        clear_runtime_credential(vendor, data.get("persist") is True)
                    else:
                        set_runtime_credential(
                            vendor, data.get("api_key"), data.get("base_url"), data.get("persist") is True
                        )
                    return JSONResponse(
                        dict(
                            ok=True,
                            provider=scrub(
                                vendor + (":" + data["model"] if data.get("model") else ""), [data.get("api_key")]
                            ),
                            providers=provider_status_catalog(),
                        )
                    )
                if path == "/api/eval/run":
                    if c.eval_task and not c.eval_task.done():
                        raise ValueError("Evaluation already running")
                    names = data.get("benchmarks", ["robodojo", "robotwin", "libero"])
                    if (
                        not isinstance(names, list)
                        or not names
                        or any(not isinstance(n, str) or n not in list_benchmarks() for n in names)
                    ):
                        raise ValueError("Unknown benchmarks")
                    config = validate_eval_config(
                        dict(
                            benchmarks=[dict(name=n, backend=data.get("backend", "real")) for n in names],
                            providers=[data["provider"]],
                            episodes=max(1, min(20, int(data.get("episodes", 1)))),
                            max_turns=data.get("max_turns", 8),
                            record=False,
                        )
                    )
                    c.eval_state = dict(
                        status="running", progress="Starting matrix", summary=None, leaderboard_md="", error=None
                    )
                    c.eval_task = asyncio.create_task(c.run_matrix(config))
                    return JSONResponse(c.eval_state)
                elif path == "/api/eval/stop":
                    if c.eval_task:
                        c.eval_task.cancel()
                        await asyncio.gather(c.eval_task, return_exceptions=True)
                    c.eval_state.update(status="idle", progress="Stopped")
                    return JSONResponse(c.eval_state)
                elif path == "/api/benchmark":
                    if c.agent_task and not c.agent_task.done():
                        raise ValueError("Stop the agent before switching benchmarks")
                    if set(data) - {"benchmark", "backend", "task"}:
                        raise ValueError("Configure worker addresses and paths on the command line")
                    new = create_adapter(
                        **data,
                        sim_python=sim_python if data.get("benchmark") == benchmark else None,
                        remote_url=remote_url if data.get("backend") == "remote" else None,
                    )
                    new._streaming_rtc = True
                    new.set_realtime_stream(True)
                    c.motions.interrupt()
                    c.adapter = new
                    a.close()
                    c._latest_jpegs.clear()
                    c.last_click_result = None
                    c.adapter._last_visual_gesture = None
                    c.agent_state.update(last_srl="", last_cursor_xy=None, last_click_xy=None)
                elif path == "/api/agent/stop":
                    if c.agent_task and not c.agent_task.done():
                        c.agent_task.cancel()
                        if c._sink_ticking:
                            c.action("e_hold")
                    c.agent_state["status"] = "idle"
                elif path == "/api/agent/run":
                    if not c.agent_runner:
                        c.agent_state.update(status="error", error="No agent runner attached")
                    elif c.agent_task and not c.agent_task.done():
                        raise ValueError("Agent already running")
                    else:
                        c.agent_state.update(
                            status="running", provider=data.get("provider", ""), task_prompt=data.get("prompt", "")
                        )
                        c.agent_task = asyncio.create_task(c.run_agent(data))
                else:
                    if path == "/api/cockpit_click":
                        x, y = float(data["x"]), float(data["y"])
                        hit = resolve_cockpit_click(c.layout, x, y, shapes=c.camera_shapes())
                        kind = hit.pop("kind")
                        result = hit
                        if kind == "camera_click":
                            path = "/api/click_steer"
                            data = hit
                        elif kind == "polar_pad":
                            path = "/api/polar_step"
                            data = hit
                        elif kind == "button":
                            key = hit["id"]
                            path = "/api/action"
                            data = {
                                "action": {
                                    "arm_toggle": "toggle_arm",
                                    "click_steer": "toggle_click_steer",
                                }.get(key, key)
                            }
                            if key.startswith("arm_") and key != "arm_toggle":
                                data = dict(action="set_arm", value=key[4:])
                            if key.startswith("scale_"):
                                data = dict(action="set_scale", value=key[6:])
                    if path[5:] in _COMMANDS:
                        return await execute_command(path[5:], data, robot_view)
                payload = c._publish(sample, response=True, robot_view=robot_view)
                payload["results" if path == "/api/srl" else "result"] = result
            return JSONResponse(robot_packet(payload) if robot_view else payload)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            if robot_view:
                if request.method == "GET":
                    return JSONResponse({"error": "Robot feedback unavailable"}, 503)
                async with c.lock:
                    receipt = c.motions.fail(None, exc)
                return JSONResponse(
                    {"error": "Robot command failed. Check current feedback before retrying.", "motion": receipt}, 400
                )
            return JSONResponse(
                {
                    "error": scrub(
                        str(exc),
                        [
                            data.get("api_key")
                            if isinstance(data, dict) and isinstance(data.get("api_key"), str)
                            else None
                        ],
                    )
                },
                400,
            )

    async def websocket(ws):
        if not same_origin(ws):
            await ws.close(code=1008)
            return
        await ws.accept()
        queue = asyncio.Queue(maxsize=1)
        pose_only = ws.url.path == "/ws/pose"
        subscribers = c.pose_subscribers if pose_only else c.subscribers
        subscribers.add(queue)

        async def write_latest():
            while True:
                packet = await queue.get()
                await asyncio.wait_for(ws.send_json(packet), 1)

        async def receive_disconnect():
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass

        sender = asyncio.create_task(write_latest())
        receiver = asyncio.create_task(receive_disconnect())
        try:
            if not pose_only:
                await c.broadcast()
            await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
        finally:
            subscribers.discard(queue)
            sender.cancel()
            receiver.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(sender, receiver, return_exceptions=True)

    async def ws_video(ws):
        camera = ws.path_params["camera"]
        if camera not in ("head", "left_wrist", "right_wrist"):
            await ws.close(code=1008)
            return
        if not same_origin(ws):
            await ws.close(code=1008)
            return
        await ws.accept()
        event = asyncio.Event()
        waiters = c._video_waiters.setdefault(camera, set())
        waiters.add(event)

        async def send_frames():
            async with c.lock:
                if camera not in c._latest_jpegs:
                    c.publish_frames(_frames_for_display(c.adapter))
            last_sent_seq = -1
            while True:
                event.clear()
                seq = c._frame_seq
                data = c._latest_jpegs.get(camera)
                if data is not None and seq > last_sent_seq:
                    await ws.send_bytes(data)
                    last_sent_seq = seq
                await event.wait()

        sender = asyncio.create_task(send_frames())

        async def receive_disconnect():
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass

        receiver = asyncio.create_task(receive_disconnect())
        try:
            await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiters.discard(event)
            sender.cancel()
            receiver.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(sender, receiver, return_exceptions=True)

    routes = [
        Route("/", endpoint),
        Route("/api/frame/{camera}.jpg", endpoint),
        Route("/api/{path:path}", endpoint, methods=["GET", "POST"]),
        WebSocketRoute("/ws/cockpit", websocket),
        WebSocketRoute("/ws/pose", websocket),
        WebSocketRoute("/ws", websocket),
        WebSocketRoute("/ws/video/{camera}", ws_video),
        Mount("/static", StaticFiles(directory=STATIC)),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.controller = c
    return app
