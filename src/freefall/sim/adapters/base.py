"""Unified simulation commands shared by local and worker adapters."""

from __future__ import annotations
from abc import ABC, abstractmethod


class SimEnvAdapter(ABC):
    STEP_SCALES_CM = {"micro": 0.2, "fine": 2.0, "med": 6.0, "fast": 14.0}

    @abstractmethod
    def reset(self, seed=None, task_name=None): ...
    @abstractmethod
    def get_frames(self, include_arrays: bool = True): ...
    @abstractmethod
    def get_state(self): ...
    @abstractmethod
    def click_steer(self, camera, u, v, arm=None, direct=True, enqueue_rtc=False, *, track=False): ...
    @abstractmethod
    def delta_move(self, dx_m=0.0, dy_m=0.0, dz_m=0.0, dyaw_deg=0.0, dpitch_deg=0.0, droll_deg=0.0, arm=None): ...
    @abstractmethod
    def execute_macro(self, macro, arm=None): ...

    def evaluate_episode(self) -> bool:
        """Run terminal checks once after control ends. Never a policy observation."""
        return bool(self.get_state().success)

    def get_robot_state(self):
        """Native adapters override this to skip scoring and operator diagnostics."""
        return self.get_state()

    def polar_step(self, pad, x_norm, y_norm, arm=None):
        import numpy as np

        if not np.isfinite([x_norm, y_norm]).all():
            raise ValueError("Nonfinite pad coordinates")
        # Arrow buttons supply integer axes. Native workers exchange JSON,
        # including the zero yaw sent during a vertical jog.
        x, y = map(float, np.clip([x_norm, y_norm], -1, 1))
        state = self.get_robot_state()
        s = state.step_scale_cm / 100
        if pad == "reach_lateral":
            return self.delta_move(dx_m=y * s, dy_m=-x * s, arm=arm)
        if pad == "elevation_yaw":
            return self.delta_move(dz_m=y * s, dyaw_deg=-x * (1 if state.step_scale == "micro" else 25), arm=arm)
        raise ValueError("Unknown pad")

    def execute_srl(self, command):
        from ..dsl import execute_srl_plan

        return execute_srl_plan(self, command)

    def double_pick(self, camera, u, v, arm=None):
        result = self.click_steer(camera, u, v, arm)
        if not result.ok:
            return result.to_dict()
        return self.execute_macro("grasp_lift", arm)

    def drag_move(self, camera, u1, v1, u2, v2, arm=None, axis="xy"):
        """A planar drag changes X/Y only. A height drag uses image displacement."""
        from ..camera_math import camera_target

        if axis not in ("xy", "z"):
            raise ValueError("Expected xy or z drag")
        state = self.get_robot_state()
        if state.e_hold or not state.click_to_steer:
            return {"ok": False}
        if state.dry_run or not state.armed:
            return {"ok": True, "dry_run": True}
        side = arm or state.active_arm
        if side == "dual":
            side = "right"
        if side not in state.arms:
            raise ValueError("Unavailable arm")
        if axis == "z":
            shape = state.meta.get("camera_shapes", {}).get(camera)
            height = shape[0] if shape else self.get_frames(include_arrays=False)[camera].rgb.shape[0]
            dz = (v1 - v2) * 0.30 / height
            if not -0.15 <= dz <= 0.15:
                raise ValueError("Height drag exceeds half the image height")
            return self.delta_move(dz_m=dz, arm=side)
        frame = self._gesture_frame(camera) if hasattr(self, "_gesture_frame") else self.get_frames()[camera]
        target, _ = camera_target(frame, u2, v2)
        x, y, _ = state.arms[side].eef_pos
        return self.delta_move(dx_m=float(target[0] - x), dy_m=float(target[1] - y), arm=side)

    def drag_pick_place(self, camera, u1, v1, u2, v2, arm=None):
        self.double_pick(camera, u1, v1, arm)
        self.click_steer(camera, u2, v2, arm)
        return self.execute_macro("release", arm)

    def set_realtime_stream(self, enabled: bool):
        return None

    def step_idle_physics(self):
        """Optionally keep the scene moving while a decision is pending."""
        return False

    def step_rtc_tick(self):
        return False

    def rtc_status(self):
        return {"queue_depth": 0, "hz": 30.0}

    def set_active_arm(self, arm):
        if arm not in self.get_robot_state().available_arms:
            raise ValueError("Unknown arm")
        self._active_arm = arm

    def set_step_scale(self, scale):
        self._step_scale_cm = self.STEP_SCALES_CM[scale]
        self._step_scale = scale

    def set_armed(self, armed):
        self._armed = bool(armed)

    def set_dry_run(self, dry_run):
        self._dry_run = bool(dry_run)

    def set_e_hold(self, hold):
        self._e_hold = bool(hold)

    def set_click_to_steer(self, enabled):
        self._click_to_steer = bool(enabled)

    def set_show_segmentation(self, enabled):
        self._show_segmentation = bool(enabled)

    def close(self):
        return None


class NativeSimAdapter(SimEnvAdapter):
    """Shared cockpit controls. Subclasses supply all observations and task verdicts."""

    def __init__(self, benchmark, task_name):
        self.benchmark = benchmark
        self.task_name = task_name
        self.arm_ids = ("right",) if benchmark == "libero" else ("left", "right")
        self._active_arm = "right"
        self.set_step_scale("med")
        self._armed = self._click_to_steer = True
        self._dry_run = self._e_hold = self._show_segmentation = False
        self.reset()

    def _target(self, camera, u, v):
        from ..camera_math import camera_target

        return camera_target(self.get_frames()[camera], u, v)

    def _grasp_target(self, frame, u, v):
        from ..camera_math import camera_target, centre_grasp_patch

        point, depth = camera_target(frame, u, v)
        target = centre_grasp_patch(frame, u, v, point, depth)
        self._last_grasp = dict(
            camera=frame.name,
            pixel=[float(u), float(v)],
            sampled_m=point.tolist(),
            commanded_m=target.tolist(),
            correction_mm=((target - point) * 1000).tolist(),
        )
        return target

    def set_show_segmentation(self, enabled):
        if enabled:
            raise ValueError("Simulator segmentation is unavailable in camera control")
        self._show_segmentation = False

    def _reset_state(self):
        self._last_visual_gesture = None
        self._last_grasp = None
        self._grip_commands = {}
        self._jog_goal = None
        self._tracking = None
        self.step_index = 0
        self.target_world_pos = {}
        self.last_command = "reset"
        self.last_delta_cm = None
        return self.get_state()

    def _approach_tracker(self, track, frame, u, v, point, side):
        from ..visual_track import TrackedApproach

        self._tracking = None
        if (
            track
            and frame.name == "head"
            and self._realtime_stream
            and self._armed
            and self._click_to_steer
            and not self._dry_run
            and not self._e_hold
        ):
            self._tracking = TrackedApproach(frame, u, v, point, side)
        return self._tracking

    def _refine_approach(self, tracker, goal):
        if (
            tracker is None
            or tracker is not self._tracking
            or tracker.lost
            or tracker.checks >= 12
            or self.last_command != "click"
            or not self._click_to_steer
        ):
            return False
        point = tracker.update(self.get_frames()["head"])
        if point is None:
            return False
        self.target_world_pos[tracker.side] = point.tolist()
        goal[:2] = point[:2]
        return True

    def delta_move(self, dx_m=0.0, dy_m=0.0, dz_m=0.0, dyaw_deg=0.0, dpitch_deg=0.0, droll_deg=0.0, arm=None):
        """Reject malformed commands before replacing or appending any queued motion."""
        import math

        operands = (dx_m, dy_m, dz_m, dyaw_deg, dpitch_deg, droll_deg)
        if not all(math.isfinite(value) for value in operands):
            raise ValueError("Motion operands must be finite")
        return self._delta_move(*operands, arm)

    def _start_jog(self, side, position, quat_wxyz, translation, angles_xyz_deg):
        """Resolve a relative world-axis command at the measured pinch centre."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        turn = Rotation.from_euler("xyz", angles_xyz_deg, degrees=True)
        current = Rotation.from_quat(np.roll(quat_wxyz, -1))
        target = np.add(position, translation)
        rotation = turn * current
        self._jog_goal = side, target, rotation
        self.last_command = "delta"
        return target, rotation.as_matrix()

    def _emit_pose(self):
        """Send measured links only. No camera read, score, prediction or physics step."""
        sink = getattr(self, "_pose_sink", None)
        if sink is not None:
            sink(
                dict(
                    benchmark=self.benchmark,
                    task=self.task_name,
                    tick=self.step_index + 1,
                    chunk=self._active_chunk_id,
                    links={side: self._measured_links(side) for side in self.arm_ids},
                )
            )

    def _motion_feedback(self, state):
        """Expose residuals from robot feedback even if the step budget ran out."""
        state.meta["grip_commands"] = dict(getattr(self, "_grip_commands", {}))
        tracking = getattr(self, "_tracking", None)
        if tracking and state.last_command == "click":
            state.meta["tracking"] = dict(
                arm=tracking.side, updates=tracking.updates, checks=tracking.checks, lost=tracking.lost
            )
        if state.last_command == "delta" and getattr(self, "_jog_goal", None):
            import numpy as np
            from scipy.spatial.transform import Rotation

            side, goal, rotation = self._jog_goal
            arm = state.arms[side]
            actual = Rotation.from_quat(np.roll(arm.eef_quat_wxyz, -1))
            delta = (goal - arm.eef_pos) * 1000
            orientation_error = rotation * actual.inv()
            state.meta["jog"] = dict(
                arm=side,
                remaining_mm=delta.round(3).tolist(),
                error_mm=round(float(np.linalg.norm(delta)), 3),
                angle_error_deg=round(float(np.rad2deg(orientation_error.magnitude())), 3),
                # Signed shortest rotation from measured to requested orientation in world axes.
                rotation_error_xyz_deg=orientation_error.as_rotvec(degrees=True).round(3).tolist(),
                pending=bool(self.rtc_status()["queue_depth"]),
            )
        if hasattr(self, "_interactive"):
            state.meta["profile"] = "interactive" if self._interactive else "quality"
        return state

    def _arm(self, arm):
        arm = arm or self._active_arm
        if arm == "dual" or len(self.arm_ids) == 1:
            return "right"
        if arm not in self.arm_ids:
            raise ValueError("Unknown arm")
        return arm

    def _state(self):
        from ..types import ArmState, SimState

        # Temporary fields are populated from each engine's observations
        # before get_state returns. No scene or IK model is constructed here.
        arms = {
            side: ArmState(side, [], [], (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0, False, None, 0.0, False, 0.0, [])
            for side in self.arm_ids
        }
        return SimState(
            benchmark=self.benchmark,
            backend=self.backend,
            engine_label=self.engine_label,
            task_name=self.task_name,
            task_description=self.task_name,
            step_index=self.step_index,
            arms=arms,
            active_arm=self._active_arm,
            step_scale=self._step_scale,
            step_scale_cm=self._step_scale_cm,
            armed=self._armed,
            dry_run=self._dry_run,
            e_hold=self._e_hold,
            click_to_steer=self._click_to_steer,
            show_segmentation=self._show_segmentation,
            success=False,
            last_command=self.last_command,
            last_delta_cm=self.last_delta_cm,
            target_world_pos=self.target_world_pos,
            target_uv_proj={},
            objects=[],
            meta={"control_source": "rgbd", "last_grasp": getattr(self, "_last_grasp", None)},
            hz=self.rtc_status()["hz"],
            available_arms=list(self.arm_ids) + (["dual"] if len(arms) > 1 else []),
            available_tasks=[self.task_name],
        )
