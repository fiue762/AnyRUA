"""Isolated worker transports and typed RPC proxy."""

from __future__ import annotations
import json
import subprocess
import threading
from pathlib import Path
import numpy as np
from .base import SimEnvAdapter
from ..types import SimState, ArmState, CameraFrame, CameraCalibration, ClickSteerResult


class HttpTransport:
    def __init__(self, base_url):
        import httpx

        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=120)

    def call(self, method, params):
        r = self.client.post("/rpc", json={"method": method, "params": params})
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(data["error"])
        return data["result"]

    def close(self):
        self.client.close()


class SubprocessTransport:
    def __init__(self, python_bin, benchmark, task_name=None, extra_args=None):
        # Only expose this distribution's freefall package. Prepending the
        # cockpit's entire site-packages directory can shadow the worker's
        # native NumPy / SciPy ABI when the two Pythons differ.
        root = str(Path(__file__).resolve().parents[3])
        bootstrap = (
            "import sys, runpy; sys.path.insert(0, sys.argv.pop(1)); "
            "import freefall; sys.path.pop(0); "
            "runpy.run_module('freefall.sim.adapters.worker', run_name='__main__', alter_sys=True)"
        )
        args = [python_bin, "-c", bootstrap, root, "--stdio", "--benchmark", benchmark]
        if task_name:
            args += ["--task", task_name]
        self.process = subprocess.Popen(
            args + (extra_args or []), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.lock = threading.Lock()
        self.on_pose = None

    def call(self, method, params):
        with self.lock:
            request = {"method": method, "params": params}
            sink = self.on_pose
            if sink and method in ("stream_tick", "command_sample", "step_rtc_tick", "polar_step"):
                request["pose_stream"] = True
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            # Progress and the one terminal reply belong to this same RPC.
            # A disappearing viewer must never leave a reply for the next call.
            while True:
                line = self.process.stdout.readline()
                if not line:
                    raise RuntimeError("Simulation worker exited")
                data = json.loads(line)
                if "pose" not in data:
                    break
                if sink is not None:
                    try:
                        sink(data["pose"])
                    except RuntimeError:
                        sink = None
            if "error" in data:
                raise RuntimeError(data["error"])
            return data["result"]

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


class WorkerClientAdapter(SimEnvAdapter):
    def __init__(self, transport):
        self.transport = transport
        self._worker_gesture_seq = None
        # Reject old workers before sending even the first motion command.
        try:
            meta = self.get_state().meta
            self.robot_state_rpc = bool(meta.get("robot_state_v1"))
            self.bundled_stream = bool(meta.get("stream_tick_v1"))
            self.bundled_commands = bool(meta.get("command_sample_v1"))
            self.pose_stream = (
                self.bundled_stream
                and self.bundled_commands
                and isinstance(transport, SubprocessTransport)
                and bool(meta.get("pose_stream_v1"))
            )
        except Exception:
            self.close()
            raise

    def rtc_status(self):
        return self._status(self.transport.call("rtc_status", {}))

    def stream_tick(self, *, advance=True, idle=False, final=False, images=True, robot_view=False):
        params = dict(advance=advance, idle=idle, final=final)
        if robot_view and self.robot_state_rpc:
            params["robot_view"] = True
        if not images:
            params["images"] = False
        return self._sample(self.transport.call("stream_tick", params))

    def command_sample(self, command, arguments, *, images, robot_view=False):
        # Never replay an action on transport failure. The worker may have moved.
        params = dict(command=command, arguments=arguments, images=images)
        if robot_view and self.robot_state_rpc:
            params["robot_view"] = True
        data = self.transport.call("command_sample", params)
        return self._sample(data)

    def _sample(self, data):
        import base64

        if "state" in data:
            data["state"] = self._state(data["state"])
            data["rtc"] = self._status(data["rtc"])
        if "images" in data:
            data["images"] = {cam: base64.b64decode(image) for cam, image in data["images"].items()}
        return data

    def _status(self, status):
        # SRL resolves inside the worker. Map each new event to the same
        # local sequence as browser clicks without re-sending camera data.
        gesture = status.pop("gesture", None)
        if gesture and gesture["seq"] != self._worker_gesture_seq:
            self._worker_gesture_seq = gesture["seq"]
            self._visual_gesture_seq = getattr(self, "_visual_gesture_seq", 0) + 1
            self._last_visual_gesture = dict(gesture, seq=self._visual_gesture_seq)
        return status

    def reset(self, seed=None, task_name=None):
        return self._state(self.transport.call("reset", dict(seed=seed, task_name=task_name)))

    def _state(self, d):
        if d["backend"].startswith("real-") and (
            d.get("meta", {}).get("control_source") != "rgbd" or d.get("objects") or d.get("show_segmentation")
        ):
            raise RuntimeError("Incompatible simulator worker. Restart it with the RGB-D version of AnyRUA.")
        if isinstance(self.transport, HttpTransport):
            d.setdefault("meta", {})["remote_worker"] = True
        d["arms"] = {k: ArmState(**v) for k, v in d["arms"].items()}
        return SimState(**d)

    def get_state(self):
        return self._state(self.transport.call("get_state", {}))

    def evaluate_episode(self) -> bool:
        return bool(self.transport.call("evaluate_episode", {}))

    def get_robot_state(self):
        if not self.robot_state_rpc:
            return super().get_robot_state()
        return self._state(self.transport.call("get_robot_state", {}))

    def get_frames(self, include_arrays=True):
        return {
            name: decode_frame(frame)
            for name, frame in self.transport.call(
                "get_frames", {"include_arrays": False} if include_arrays is False else {}
            ).items()
        }

    def click_steer(self, camera, u, v, arm=None, direct=True, *, track=False):
        params = dict(camera=camera, u=u, v=v, arm=arm, direct=direct)
        if track:
            params["track"] = True
        return ClickSteerResult(**self.transport.call("click_steer", params))

    def delta_move(self, dx_m=0.0, dy_m=0.0, dz_m=0.0, dyaw_deg=0.0, dpitch_deg=0.0, droll_deg=0.0, arm=None):
        return self.transport.call(
            "delta_move",
            dict(
                dx_m=dx_m, dy_m=dy_m, dz_m=dz_m, dyaw_deg=dyaw_deg, dpitch_deg=dpitch_deg, droll_deg=droll_deg, arm=arm
            ),
        )

    def execute_macro(self, macro, arm=None):
        return self.transport.call("execute_macro", dict(macro=macro, arm=arm))

    def execute_srl(self, command):
        return self.transport.call("execute_srl", {"command": command})

    def close(self):
        self.transport.close()


for _name, _arg in [
    ("realtime_stream", "enabled"),
    ("active_arm", "arm"),
    ("step_scale", "scale"),
    ("armed", "armed"),
    ("dry_run", "dry_run"),
    ("e_hold", "hold"),
    ("click_to_steer", "enabled"),
    ("show_segmentation", "enabled"),
]:

    def setter(self, value, name=_name, arg=_arg):
        return self.transport.call("set_" + name, {arg: value})

    setattr(WorkerClientAdapter, "set_" + _name, setter)


def decode_frame(data):
    import base64
    import io
    import zlib
    from PIL import Image

    c = dict(data["calibration"])
    for key in ("intrinsics", "extrinsics_world_from_cam"):
        c[key] = np.asarray(c[key])
    rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(data["rgb_jpeg_b64"]))).convert("RGB")).copy()
    arrays = []
    for key, dtype in (("depth", np.float32), ("seg", np.int32)):
        payload = data[key + "_z_b64"]
        arrays.append(
            None
            if payload is None
            else np.frombuffer(zlib.decompress(base64.b64decode(payload)), dtype=dtype)
            .reshape(data[key + "_shape"])
            .copy()
        )
    return CameraFrame(data["name"], rgb, arrays[0], arrays[1], CameraCalibration(**c), float(data["timestamp_s"]))


class HttpWorkerAdapter(WorkerClientAdapter):
    def __init__(self, remote_url):
        super().__init__(HttpTransport(remote_url))


class SubprocessWorkerAdapter(WorkerClientAdapter):
    def __init__(self, python_bin, benchmark, task=None, backend="real"):
        super().__init__(SubprocessTransport(python_bin, benchmark, task, ["--backend", backend]))


for _method in ("double_pick", "drag_move", "drag_pick_place", "step_rtc_tick", "step_idle_physics"):

    def rpc(self, *args, _method=_method, **kwargs):
        names = {
            "double_pick": ("camera", "u", "v", "arm"),
            "drag_move": ("camera", "u1", "v1", "u2", "v2", "arm", "axis"),
            "drag_pick_place": ("camera", "u1", "v1", "u2", "v2", "arm"),
        }.get(_method, ())
        return self.transport.call(_method, dict(zip(names, args)) | kwargs)

    setattr(WorkerClientAdapter, _method, rpc)
