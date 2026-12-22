"""Optional simulator integrations; simulator imports stay inside constructors."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from functools import wraps
import numpy as np
from .base import NativeSimAdapter
from ..types import CameraCalibration, CameraFrame, ClickSteerResult
from ..camera_math import approach_clearance, camera_target


def _measured_opening(adapter, position, closed, opened):
    """Check the encoder before clipping. An infinite value would look fully open or closed."""
    if not np.isfinite([position, closed, opened]).all() or abs(opened - closed) < 1e-9:
        adapter.set_e_hold(True)
        raise RuntimeError("Invalid gripper feedback or calibration")
    return float(np.clip((position - closed) / (opened - closed), 0, 1))


def _stream_command(method):
    """Build nested commands atomically, then publish one initial control step."""

    @wraps(method)
    def run(self, *args, **kwargs):
        self._robot_feedback()
        if not self._realtime_stream or getattr(self, "_building_stream", False):
            return method(self, *args, **kwargs)
        if not self._libero_queue:
            self._last_drive = np.zeros(3)
        # The actuator already committed the current tick. Replacing a free
        # motion must not inject another physics step at the input event rate.
        manual = method.__name__ in ("click_steer", "_delta_move") and self._gripper_cmd < 0
        retarget = manual and bool(self._libero_queue) and all(p.get("manual") for p in self._libero_queue)
        prefix = []
        budget = 0 if retarget else 4
        for phase in self._libero_queue:
            if budget <= 0:
                break
            phase = dict(phase)
            if "remaining" in phase:
                phase["remaining"] = min(phase["remaining"], budget)
                budget -= phase["remaining"]
            prefix.append(phase)
        prefix_len = len(prefix)
        self._libero_queue = prefix
        self._active_chunk_id += 1
        self._building_stream = True
        try:
            result = method(self, *args, **kwargs)
        except Exception:
            self._libero_queue.clear()
            raise
        finally:
            self._building_stream = False
        if manual:
            for p in self._libero_queue[prefix_len:]:
                p["manual"] = True
        if not retarget and not getattr(self, "_resolving_srl", False):
            self.step_rtc_tick()
        return result

    return run


class RealLiberoAdapter(NativeSimAdapter):
    backend = "real-mujoco"
    engine_label = "LIBERO · MUJOCO"
    _horizon = 1000
    _warmup_steps = 15
    _cameras = {"head": "agentview", "left_wrist": "robot0_eye_in_hand", "right_wrist": "robot0_eye_in_hand"}

    def __init__(self, task_name="libero_spatial:0", **kwargs):
        self._realtime_stream = False
        self._libero_queue: list[dict] = []
        self._srl_queue: list = []
        self._active_chunk_id = 0
        os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils import camera_utils

        self.CU = camera_utils
        self.task_name = task_name or "libero_spatial:0"
        parts = self.task_name.split(":")
        suite = benchmark.get_benchmark_dict()[parts[0]]()
        self.task_language = suite.get_task(int(parts[1]) if len(parts) > 1 else 0).language
        self.env = OffScreenRenderEnv(
            bddl_file_name=suite.get_task_bddl_file_path(int(parts[1]) if len(parts) > 1 else 0),
            horizon=self._horizon,
            camera_heights=240,
            camera_widths=384,
            camera_depths=True,
        )
        super().__init__("libero", self.task_name)

    def reset(self, seed=None, task_name=None):
        self._libero_queue.clear()
        self._srl_queue.clear()
        if task_name and task_name != self.task_name:
            raise ValueError("Create a new adapter to change LIBERO tasks")
        if seed is not None:
            self.env.seed(seed)
        self.obs = self.env.reset()
        for _ in range(self._warmup_steps):
            self.obs, _, _, _ = self.env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
        self._last_drive = np.zeros(3)
        self._gripper_cmd = -1.0
        self.initial_eef = self._robot_feedback()[0].copy()
        return self._reset_state()

    def _robot_feedback(self):
        """Latch hold before another control step if any required reading is unusable."""

        def reading(key, size):
            data = np.asarray(self.obs[key], dtype=float)
            if data.shape != (size,) or not np.isfinite(data).all():
                raise ValueError(key)
            return data

        try:
            position = reading("robot0_eef_pos", 3)
            joints = reading("robot0_joint_pos", 7)
            quat = reading("robot0_eef_quat", 4)
            opening = reading("robot0_gripper_qpos", 2)
            if not np.isclose(quat @ quat, 1.0, atol=1e-3):
                raise ValueError("robot0_eef_quat")
            return position, joints, quat, opening
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.set_e_hold(True)
            raise RuntimeError("Missing or invalid LIBERO robot feedback") from exc

    def get_robot_state(self):
        position, joints, quat, opening = self._robot_feedback()
        state = self._state()
        arm = state.arms["right"]
        arm.eef_pos = tuple(position)
        arm.joint_positions = joints.tolist()
        arm.joint_names = [f"robot0_joint{i}" for i in range(1, len(arm.joint_positions) + 1)]
        x, y, z, w = quat
        arm.eef_quat_wxyz = (w, x, y, z)
        state.task_description = self.task_language
        state.meta["camera_shapes"] = {
            name: self.obs[key + "_image"].shape[:2]
            for name, key in self._cameras.items()
            if key + "_image" in self.obs
        }
        arm.gripper_open = float(np.clip(np.sum(np.abs(opening)) / 0.08, 0, 1))
        return self._motion_feedback(state)

    def get_state(self):
        state = self.get_robot_state()
        state.arms["right"].link_positions = [
            self.env.sim.data.get_body_xpos("robot0_link" + str(i)).tolist() for i in range(1, 8)
        ]
        state.available_tasks = ["libero_spatial:0", "libero_object:0", "libero_goal:0", "libero_10:0"]
        state.success = bool(self.env.check_success())
        return state

    def get_frames(self, include_arrays: bool = True):
        frames = {}
        for name, camera in self._cameras.items():
            rgb = self.obs[camera + "_image"][::-1].copy()
            depth = (
                self.CU.get_real_depth_map(self.env.sim, np.clip(self.obs[camera + "_depth"], 0.0, 1.0))[
                    ::-1, :, 0
                ].astype(np.float32)
                if include_arrays
                else None
            )
            h, w = rgb.shape[:2]
            calibration = CameraCalibration(
                name,
                w,
                h,
                self.CU.get_camera_intrinsic_matrix(self.env.sim, camera, h, w),
                self.CU.get_camera_extrinsic_matrix(self.env.sim, camera),
                "opencv",
            )
            frames[name] = CameraFrame(name, rgb, depth, None, calibration, time.time())
        return frames

    def _step(self, action):
        try:
            # Count our own commands, including settling. The benchmark done
            # signal may encode task success and cannot guide control.
            if self.step_index + self._warmup_steps >= self._horizon:
                raise RuntimeError("LIBERO episode ended")
            self.obs, _, _, _ = self.env.step(action)
        except Exception:
            # A terminated episode cannot consume any more queued steps.
            self._libero_queue.clear()
            self._srl_queue.clear()
            self._last_drive = np.zeros(3)
            raise
        self.step_index += 1
        self._robot_feedback()

    def set_realtime_stream(self, enabled: bool):
        self._realtime_stream = bool(enabled)
        if not enabled:
            self._libero_queue.clear()
            self._srl_queue.clear()
            self._last_drive = np.zeros(3)

    def set_e_hold(self, hold):
        super().set_e_hold(hold)
        if hold:
            self._libero_queue.clear()
            self._srl_queue.clear()
            self._last_drive = np.zeros(3)

    def _enqueue_toward(
        self, target, gripper, max_steps=50, tol=0.009, kp=4.5, arc_clearance=0.06, start_pos=None, rotation=None
    ):
        target = np.asarray(target, dtype=float).copy()
        if start_pos is None and self._libero_queue and self._libero_queue[-1].get("manual"):
            # The retained sample never reaches the superseded goal. Use the
            # measured pose for the new arc-length and clearance decision.
            start_pos = self.obs["robot0_eef_pos"]
        if start_pos is None:
            start_pos = next(
                (p["target"] for p in reversed(self._libero_queue) if p["kind"] == "move"), self.obs["robot0_eef_pos"]
            )
        start_pos = np.asarray(start_pos)
        if arc_clearance > 0 and np.linalg.norm((target - start_pos)[:2]) > 0.08:
            self._enqueue_toward(
                [target[0], target[1], max(start_pos[2], target[2] + arc_clearance)],
                gripper,
                max_steps,
                tol,
                kp,
                0,
                start_pos,
            )
        self._libero_queue.append(
            dict(
                kind="move",
                target=target,
                gripper=float(gripper),
                tol=tol,
                remaining=max_steps,
                kp=kp,
                prev_delta=None,
                transit=bool(np.linalg.norm(target - start_pos) > 0.012),
                rotation=rotation,
                lifting=gripper > 0 and target[2] - start_pos[2] > 0.03,
            )
        )
        return 0

    def _pose_error(self, phase):
        delta = phase["target"] - self.obs["robot0_eef_pos"]
        angular = np.zeros(3)
        if phase["rotation"] is not None:
            from scipy.spatial.transform import Rotation

            measured = Rotation.from_quat(self.obs["robot0_eef_quat"])
            angular = (Rotation.from_matrix(phase["rotation"]) * measured.inv()).as_rotvec()
        return delta, angular

    @staticmethod
    def _at_goal(phase, delta, angular):
        return np.linalg.norm(delta) < phase["tol"] and np.linalg.norm(angular) < np.deg2rad(0.16)

    def _move_action(self, phase):
        """Use measured pose for both streamed and blocking OSC commands."""
        delta, angular = self._pose_error(phase)
        if self._at_goal(phase, delta, angular):
            return None
        prev = phase["prev_delta"]
        action = np.zeros(7)
        # Integrate only near a precise endpoint. Cap the correction and
        # discard it at a crossing or a new phase to avoid pushing on contact.
        trim = np.zeros(3)
        # Allow for gravity under load only on a rising trajectory.
        radius, limit = (0.012, 0.08) if phase["lifting"] else (0.003, 0.018)
        transit = phase.get("manual") and phase["transit"] and phase["gripper"] < 0
        stall_ratio = 0.88 if transit else 0.65
        if (
            phase["tol"] < 0.001
            and prev is not None
            and stall_ratio * np.linalg.norm(prev) < np.linalg.norm(delta) < radius
        ):
            trim = np.where(delta * prev > 0, np.clip(phase.get("trim", 0) + 3.0 * delta, -limit, limit), 0)
        phase["trim"] = trim
        drive = phase["kp"] * delta + trim + (0 if prev is None else 0.5 * (delta - prev))
        if phase.get("manual") and phase["gripper"] < 0 and phase["tol"] < 0.001:
            prior = getattr(self, "_last_drive", np.zeros(3))
            # A fast actuator needs the nominal feedback gains for braking.
            if (
                prev is not None
                and (not transit or np.linalg.norm(prior) > 0.05)
                and np.linalg.norm(delta - prev) > 0.045 * np.linalg.norm(prior) + 0.0001
            ):
                phase["braking"] = True
            if not phase.get("braking"):
                # Brake in proportion to measured travel, including lateral
                # drift. Use gentler gains for short adjustments.
                kp, kd = (36, 34) if transit else (25, 9)
                drive = kp * delta + trim + (0 if prev is None else kd * (delta - prev))
                drive = prior + np.clip(drive - prior, -0.14, 0.14)
        action[:3] = np.clip(drive, -0.45, 0.45)
        action[3:6] = np.clip(1.9 * angular, -0.18, 0.18)
        phase["prev_delta"] = delta.copy()
        return action

    def step_rtc_tick(self):
        if self._e_hold or not self._armed or self._dry_run:
            return False
        while self._libero_queue or self._srl_queue:
            self._robot_feedback()
            if not self._libero_queue:
                self._resolving_srl = True
                try:
                    self._srl_queue.pop(0)()
                finally:
                    self._resolving_srl = False
                continue
            phase = self._libero_queue[0]
            before = np.asarray(self.obs["robot0_eef_pos"]).copy()
            if phase.get("tracker") and self.step_index % 4 == 0:
                if self._refine_approach(phase["tracker"], phase["target"]):
                    phase["prev_delta"] = None
                    phase.pop("trim", None)
            action = self._move_action(phase) if phase["kind"] == "move" else np.zeros(7)
            if phase["remaining"] <= 0 or action is None:
                self._libero_queue.pop(0)
                continue
            action[-1] = self._gripper_cmd = phase["gripper"]
            self._step(action)
            self._last_drive = action[:3].copy() if phase.get("manual") else np.zeros(3)
            phase["remaining"] -= 1
            # A final measured sample can finish a static move in this tick.
            # Keep the next camera check for a tracked approach.
            if phase["remaining"] <= 0 or (
                phase.get("manual") and not phase.get("tracker") and self._at_goal(phase, *self._pose_error(phase))
            ):
                self._libero_queue.pop(0)
            self.last_delta_cm = tuple((self.obs["robot0_eef_pos"] - before) * 100)
            return True
        return False

    def rtc_status(self):
        return dict(
            hz=20.0,
            queue_depth=len(self._srl_queue) + sum(p.get("remaining", 1) for p in self._libero_queue),
            active_chunk_id=self._active_chunk_id,
            fixed_prefix=0 if all(p.get("manual") for p in self._libero_queue) else 4,
            blend_horizon=0,
            mode="osc",
            current_tick=self.step_index,
        )

    def _toward(self, target, gripper=-1.0, max_steps=50, tol=0.009, kp=4.5, arc_clearance=0.06, rotation=None):
        self._enqueue_toward(target, gripper, max_steps, tol, kp, arc_clearance, rotation=rotation)
        if self._realtime_stream:
            return 0
        start = self.step_index
        while self.step_rtc_tick():
            pass
        return self.step_index - start

    def _pick_world(self, target):
        # The gripper site should close slightly below the visible surface.
        grasp_pt = np.asarray(target) - [0, 0, 0.008]
        self._toward(grasp_pt + [0, 0, 0.09])
        self._toward(grasp_pt, arc_clearance=0, tol=0.002, kp=8.0)
        self.execute_macro("close")
        lift = grasp_pt + [0, 0, 0.20]
        self._toward(lift, gripper=1.0, max_steps=90, arc_clearance=0, tol=0.0007, kp=9.0)
        return float(np.linalg.norm(lift - self.obs["robot0_eef_pos"]))

    @_stream_command
    def click_steer(self, camera, u, v, arm=None, direct=True, *, track=False):
        frame = self.get_frames()[camera]
        before = np.asarray(self.obs["robot0_eef_pos"]).copy()
        target, depth = camera_target(frame, u, v)
        jac = self.env.sim.data.get_site_jacp("gripper0_grip_site").reshape(3, -1)
        indices = self.env.robots[0]._ref_joint_vel_indexes
        jac = jac[:, indices]
        clearance = 0.08 if self._gripper_cmd > 0 else approach_clearance(frame, target)
        move_target = target + [0, 0, clearance]
        delta = move_target - before
        dq = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(3) * 0.001, delta)
        joints = np.asarray(self.obs["robot0_joint_pos"]) + dq
        blocked = self._e_hold or not self._click_to_steer
        dry = self._dry_run or not self._armed
        tracker = self._approach_tracker(track and self._gripper_cmd < 0, frame, u, v, target, "right")
        steps = 0
        if not blocked and not dry:
            if self._gripper_cmd > 0:
                steps += self._toward(target + [0, 0, 0.18], gripper=self._gripper_cmd, arc_clearance=0.14)
                steps += self._toward(move_target, gripper=self._gripper_cmd, arc_clearance=0, tol=0.0007, kp=9.0)
            else:
                steps = self._toward(move_target, gripper=self._gripper_cmd, max_steps=80, tol=0.0007, kp=9.0)
                if tracker:
                    self._libero_queue[-1]["tracker"] = tracker
        after = np.asarray(self.obs["robot0_eef_pos"])
        self.target_world_pos["right"] = target.tolist()
        self.last_delta_cm = tuple((after - before) * 100)
        self.last_command = "click"
        return ClickSteerResult(
            not blocked,
            camera,
            u,
            v,
            depth,
            target.tolist(),
            before.tolist(),
            after.tolist(),
            delta.tolist(),
            (after - before).tolist(),
            joints.tolist(),
            float(np.linalg.norm(delta - jac @ dq)),
            steps,
            dry,
            "Blocked" if blocked else "OK",
        )

    @_stream_command
    def _delta_move(self, dx_m, dy_m, dz_m, dyaw_deg, dpitch_deg, droll_deg, arm):
        if not self._e_hold and self._armed and not self._dry_run:
            target, rotation = self._start_jog(
                "right",
                self.obs["robot0_eef_pos"],
                np.roll(self.obs["robot0_eef_quat"], 1),
                [dx_m, dy_m, dz_m],
                [droll_deg, dpitch_deg, dyaw_deg],
            )
            self._toward(
                target,
                gripper=self._gripper_cmd,
                tol=0.00025,
                kp=9.0,
                rotation=rotation,
                arc_clearance=0.0,
                max_steps=100,
            )
        return {"ok": not self._e_hold}

    @_stream_command
    def execute_macro(self, macro, arm=None):
        if self._e_hold:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        self.last_command = macro
        if macro == "reset":
            self.reset()
        elif macro in ("ready", "home", "retract"):
            self._toward(self.initial_eef)
        elif macro == "grasp_lift":
            target = self.target_world_pos.get("right", self.obs["robot0_eef_pos"])
            self._pick_world(target)
        elif macro in ("close", "grasp", "open", "release"):
            self._gripper_cmd = -1.0 if macro in ("open", "release") else 1.0
            self._grip_commands["right"] = "open" if self._gripper_cmd < 0 else "closed"
            action = np.zeros(7)
            action[-1] = self._gripper_cmd
            if self._realtime_stream:
                self._libero_queue.append(
                    dict(kind="grip", gripper=self._gripper_cmd, remaining=18 if action[-1] > 0 else 15)
                )
                return {"ok": True}
            for _ in range(18 if action[-1] > 0 else 15):
                self._step(action)
        else:
            raise ValueError("Unknown macro: " + macro)
        return {"ok": True}

    @_stream_command
    def double_pick(self, camera, u, v, arm=None):
        if self._e_hold or not self._click_to_steer:
            return {"ok": False}
        frame = self.get_frames()[camera]
        target = self._grasp_target(frame, u, v)
        if self._dry_run or not self._armed:
            return {
                "ok": True,
                "dry_run": True,
                "target_world": target.tolist(),
                "ik_residual_m": 0.0,
            }
        residual = self._pick_world(target)
        self.target_world_pos["right"] = target.tolist()
        self.last_command = "double_pick"
        return {
            "ok": True,
            "target_world": target.tolist(),
            "ik_residual_m": residual,
        }

    @_stream_command
    def drag_pick_place(self, camera, u1, v1, u2, v2, arm=None):
        if self._e_hold or not self._click_to_steer:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        frame = self.get_frames()[camera]
        source = self._grasp_target(frame, u1, v1)
        target, _ = camera_target(frame, u2, v2)
        self._pick_world(source)
        self.target_world_pos["right"] = target.tolist()
        self.last_command = "drag_pick_place"
        self._toward(target + [0, 0, 0.18], gripper=1.0, arc_clearance=0.14)
        target = target + [0, 0, 0.08]
        self._toward(target, gripper=1.0, arc_clearance=0, tol=0.0007, kp=9.0)
        self.execute_macro("open")
        self._toward(target + [0, 0, 0.12], arc_clearance=0)
        return {"ok": True}

    def close(self):
        self.env.close()


class _UnplannedMotion(RuntimeError):
    pass


def _interactive_profile(name):
    value = os.getenv(f"ANYRUA_{name}_PROFILE", "interactive")
    if value not in ("interactive", "quality"):
        raise ValueError(f"Unsupported {name} profile: {value}")
    return value == "interactive"


class RealRoboTwinAdapter(NativeSimAdapter):
    backend = "real-sapien"
    engine_label = "ROBOTWIN · SAPIEN"
    available_tasks = [
        "pick_dual_bottles",
        "adjust_bottle",
        "click_bell",
        "press_stapler",
        "click_alarmclock",
        "blocks_ranking_rgb",
        "move_can_pot",
        "beat_block_hammer",
    ]

    def __init__(self, task_name=None, **kwargs):
        self._realtime_stream = False
        self._interactive = _interactive_profile("ROBOTWIN")
        self._cuda_display = self._interactive
        self._rt_steps: list[dict] = []
        self._obs_dirty = False
        self._obs_has_arrays = True
        self._rt_fns: list = []
        self._active_chunk_id = 0
        import importlib
        import importlib.util
        from pathlib import Path

        root = kwargs.get("robotwin_root") or os.environ.get("ROBOTWIN_ROOT") or Path.cwd() / "third_party" / "RoboTwin"
        if Path(root).is_dir():
            sys.path.insert(0, str(Path(root).resolve()))
        icd = "/etc/vulkan/icd.d/nvidia_icd.json"
        if sys.platform.startswith("linux") and os.path.exists(icd):
            os.environ.setdefault("VK_ICD_FILENAMES", icd)
        try:
            importlib.import_module("sapien")
            if not Path(root).is_dir():
                raise RuntimeError("RoboTwin directory missing; set ROBOTWIN_ROOT")
            self.robotwin_root = Path(root).resolve()
            missing_curobo = (
                getattr(sys.modules.get("curobo"), "_robotwin_placeholder", False)
                or importlib.util.find_spec("curobo") is None
            )
            if missing_curobo:
                from types import ModuleType
                from importlib.machinery import ModuleSpec

                # Satisfy the optional planner's imports without implementing it.
                symbols = {
                    "curobo": (),
                    "curobo.types": (),
                    "curobo.types.math": ("Pose",),
                    "curobo.types.robot": ("JointState",),
                    "curobo.wrap": (),
                    "curobo.wrap.reacher": (),
                    "curobo.wrap.reacher.motion_gen": (
                        "MotionGen",
                        "MotionGenConfig",
                        "MotionGenPlanConfig",
                        "PoseCostMetric",
                    ),
                    "curobo.util": (),
                    "curobo.util.logger": (),
                }
                for name, names in symbols.items():
                    module = ModuleType(name)
                    module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
                    module.__path__ = []
                    for symbol in names:
                        setattr(module, symbol, type(symbol, (), {}))
                    sys.modules[name] = module
                    parent, _, child = name.rpartition(".")
                    if parent:
                        setattr(sys.modules[parent], child, module)
                sys.modules["curobo"]._robotwin_placeholder = True
                sys.modules["curobo.util.logger"].setup_logger = lambda *a, **kw: None
            with self._in_root():
                base = importlib.import_module("envs._base_task")
        except ImportError as exc:
            raise ImportError("RoboTwin/SAPIEN not installed") from exc
        import yaml

        self.robotwin_root = Path(root or Path(base.__file__).parents[1]).resolve()
        self._import_module = importlib.import_module
        self._ArmTag = base.ArmTag
        self._unstable = getattr(base, "UnStableError", ())
        self.env = None

        def read(path):
            with open(path) as stream:
                return yaml.safe_load(stream)

        with self._in_root():
            config = self.robotwin_root / "env_cfg" / "task_config"
            if not config.exists():
                config = self.robotwin_root / "task_config"
            args = read(config / "demo_clean.yml")
            embodiments = read(config / "_embodiment_config.yml")
            cameras = read(config / "_camera_config.yml")
            types = args["embodiment"]
            if len(types) not in (1, 2):
                raise ValueError("Expected one or two embodiments")
            args["dual_arm"] = len(types) == 1
            args["dual_arm_embodied"] = len(types) == 1
            for side, kind in zip(("left", "right"), (types[0], types[-1])):
                directory = embodiments[kind]["file_path"]
                args[side + "_robot_file"] = directory
                robot_config = read(Path(directory) / "config.yml")
                if missing_curobo:
                    robot_config["planner"] = "mplib_screw"
                args[side + "_embodiment_config"] = robot_config
                args[side + "_robot_config"] = robot_config
            if "Large_D435" in cameras:
                args["camera"]["head_camera_type"] = "Large_D435"
            head_type = args["camera"]["head_camera_type"]
            args["head_camera_h"] = cameras[head_type]["h"]
            args["head_camera_w"] = cameras[head_type]["w"]
        args.update(render_freq=0, eval_video_log=False, collect_data=False, save_data=False)
        args["data_type"] = dict(
            rgb=True,
            depth=True,
            endpose=True,
            qpos=True,
            actor_segmentation=False,
            mesh_segmentation=False,
            pointcloud=False,
            third_view=False,
            observer=False,
        )
        self._task_args = args
        super().__init__("robotwin", task_name or self.available_tasks[0])

    def _in_root(self):
        from contextlib import contextmanager

        @contextmanager
        def context():
            previous = os.getcwd()
            try:
                os.chdir(self.robotwin_root)
                yield
            finally:
                os.chdir(previous)

        return context()

    def reset(self, seed=None, task_name=None):
        self._rt_steps = []
        self._rt_fns = []
        name = task_name or self.task_name
        if not name.isidentifier():
            raise ValueError("Invalid RoboTwin task name")
        self.close()
        self.task_name = name
        self._task_args["task_name"] = name
        with self._in_root():
            factory = getattr(self._import_module("envs." + name), name)
            start_seed = seed or 0
            for s in range(start_seed, start_seed + 10):
                self.env = factory()
                try:
                    # RoboTwin defaults to offline path tracing. Select SAPIEN's
                    # real-time camera shader before it creates the sensors.
                    import sapien

                    load_camera = self.env.load_camera

                    def realtime_camera(load_camera=load_camera, **kwargs):
                        sapien.render.set_camera_shader_dir("default")
                        return load_camera(**kwargs)

                    self.env.load_camera = realtime_camera
                    try:
                        self.env.setup_demo(now_ep_num=0, seed=s, is_test=True, **self._task_args)
                    finally:
                        self.env.load_camera = load_camera
                        sapien.render.set_camera_shader_dir("rt")
                    self.obs = self.env.get_obs()
                    break
                except self._unstable:
                    self.close()
            else:
                raise RuntimeError("RoboTwin scene remained unstable after 10 seeds")
        self._obs_dirty = False
        self._obs_has_arrays = True
        self.initial_endposes = {a: self._endpose(a).copy() for a in ("left", "right")}
        return self._reset_state()

    def set_realtime_stream(self, enabled: bool):
        self._realtime_stream = bool(enabled)
        if not enabled:
            self._rt_steps.clear()
            self._rt_fns.clear()

    def set_e_hold(self, hold):
        super().set_e_hold(hold)
        if hold:
            self._rt_steps.clear()
            self._rt_fns.clear()

    def _run_or_queue(self, fn):
        if self._realtime_stream:
            self._rt_fns.append(fn)
            self._active_chunk_id += 1
            if not getattr(self, "_resolving_srl", False):
                self.step_rtc_tick()
        else:
            with self._in_root():
                result = fn()
                self.obs = self.env.get_obs()
                return result

    def _queue_action_tuple(self, action_tuple_fn):
        if getattr(self, "_realtime_stream", False):

            def resolve():
                arm_tag, actions = action_tuple_fn()
                self._rt_fns[:0] = [lambda act=act, tag=arm_tag: self.env.move((tag, [act])) for act in actions]

            self._rt_fns.insert(0, resolve)
        else:
            self.env.move(action_tuple_fn())

    def _capture_dense_steps(self, fn):
        original = self.env.take_dense_action

        def capture(control_seq, save_freq=-1):
            lengths = []
            for side in ("left", "right"):
                arm, grip = control_seq[side + "_arm"], control_seq[side + "_gripper"]
                lengths.extend(
                    [len(arm["position"]) if arm is not None else 0, grip["num_step"] if grip is not None else 0]
                )
            for i in range(max(lengths)):
                record = {}
                for side, prefix in (("left", "l"), ("right", "r")):
                    arm, grip = control_seq[side + "_arm"], control_seq[side + "_gripper"]
                    moving = arm is not None and i < len(arm["position"])
                    gripping = grip is not None and i < grip["num_step"]
                    record[prefix + "_pos"] = arm["position"][i] if moving else None
                    record[prefix + "_vel"] = arm["velocity"][i] if moving else None
                    record[prefix + "_grip"] = grip["result"][i] if gripping else None
                    record[prefix + "_per_step"] = grip["per_step"] if gripping else None
                self._rt_steps.append(
                    {k: v.copy() if isinstance(v, (np.ndarray, list)) else v for k, v in record.items()}
                )
            return True

        self.env.take_dense_action = capture
        try:
            fn()
        finally:
            self.env.take_dense_action = original

    def step_rtc_tick(self):
        if self._e_hold or not self._armed or self._dry_run:
            return False
        with self._in_root():
            while not self._rt_steps and self._rt_fns:
                self.env.plan_success = True
                fn = self._rt_fns.pop(0)
                tail = list(self._rt_fns)
                self._rt_fns.clear()
                self._resolving_srl = True
                try:
                    self._capture_dense_steps(fn)
                except Exception:
                    self._rt_steps.clear()
                    self._rt_fns.clear()
                    tail.clear()
                    raise
                finally:
                    self._resolving_srl = False
                    self._rt_fns.extend(tail)
                    self.env.plan_success = True
            if not self._rt_steps:
                return False
            # Keep the native plan intact. Report three measured samples
            # per dense tick without waiting for extra camera renders.
            budget = 12
            while self._rt_steps and budget:
                step = self._rt_steps[0]
                if "settle" in step:
                    if budget < 5:
                        break
                    settled = self._settle_arm(*step["settle"], step["remaining"])
                    self._emit_pose()
                    if settled:
                        self._rt_steps.pop(0)
                        break
                    step["remaining"] -= 1
                    budget -= 5
                    continue
                budget -= 1
                self._rt_steps.pop(0)
                for side, prefix in (("left", "l"), ("right", "r")):
                    if step[prefix + "_pos"] is not None:
                        self.env.robot.set_arm_joints(step[prefix + "_pos"], step[prefix + "_vel"], side)
                    if step[prefix + "_grip"] is not None:
                        self.env.robot.set_gripper(step[prefix + "_grip"], side, step[prefix + "_per_step"])
                self.env.scene.step()
                if budget % 4 == 0 or not self._rt_steps or "settle" in self._rt_steps[0]:
                    self._emit_pose()
            self._obs_dirty = True
        self.step_index += 1
        return True

    def rtc_status(self):
        return dict(
            hz=40.0 if getattr(self, "_interactive", False) else 20.0,
            queue_depth=len(self._rt_steps) + len(self._rt_fns) * 20,
            active_chunk_id=self._active_chunk_id,
            fixed_prefix=0,
            blend_horizon=0,
            mode="joint_plan",
            current_tick=self.step_index,
        )

    def _display_sensors(self):
        if not getattr(self, "_cuda_display", False):
            return None
        rig = getattr(self.env, "cameras", None)
        if not callable(getattr(rig, "get_rgb", None)):
            return None
        static = dict(zip(getattr(rig, "static_camera_name", ()), getattr(rig, "static_camera_list", ())))
        cameras = {
            "head_camera": static.get("head_camera"),
            "left_camera": getattr(rig, "left_camera", None),
            "right_camera": getattr(rig, "right_camera", None),
        }
        if all(callable(getattr(cam, "get_picture_cuda", None)) for cam in cameras.values()):
            return cameras
        return None

    def _display_rgb(self, cameras):
        # All displayed sensors were triggered at the same physics step.
        # Convert only displayed cameras to packed RGB8 before host transfer.
        # Use the same truncating conversion as the SDK, not round-to-nearest.
        try:
            colors = {key: cam.get_picture_cuda("Color") for key, cam in cameras.items()}
            packed = {
                key: (color.torch()[..., :3] * 255).clamp_(0, 255).byte().contiguous() for key, color in colors.items()
            }
            return {key: image.cpu().numpy() for key, image in packed.items()}
        except (AttributeError, ImportError, RuntimeError, TypeError):
            # Vulkan-only installations still own a valid CPU capture.
            # Disable future interop attempts without stepping or re-rendering.
            self._cuda_display = False
            rgb = self.env.cameras.get_rgb()
            return {key: rgb[key]["rgb"] for key in cameras}

    def _capture_display(self, cameras):
        # Only render the three views actually shown. The SDK's get_obs()
        # also renders unused static cameras and deep-copies the recording.
        # Keep the standard path for recorders and unfamiliar camera rigs.
        env = self.env
        robot = getattr(env, "robot", None)
        if (
            getattr(env, "save_data", False)
            or getattr(env, "eval_video_log", False)
            or not callable(getattr(env, "_update_render", None))
            or not callable(getattr(env.cameras, "get_config", None))
            or not all(callable(getattr(c, "take_picture", None)) for c in cameras.values())
            or not all(
                callable(getattr(robot, f"get_{side}_{field}", None))
                for side in ("left", "right")
                for field in ("arm_real_jointState", "tcp_pose")
            )
        ):
            return None
        env._update_render()
        for sensor in cameras.values():
            sensor.take_picture()
        # Read calibration while Vulkan is rendering. Joint feedback is
        # sampled at get_state time, independently of camera readback.
        views = env.cameras.get_config()
        for key, rgb in self._display_rgb(cameras).items():
            views[key]["rgb"] = rgb
        return {"observation": views}

    def _refresh_obs(self, include_arrays: bool = True):
        dirty = getattr(self, "_obs_dirty", False)
        needs_depth = include_arrays and not getattr(self, "_obs_has_arrays", True)
        if needs_depth and not dirty:
            # SAPIEN already captured this pose for the display. Read the
            # depth attachment of that capture without rendering a new scene.
            get_depth = getattr(getattr(self.env, "cameras", None), "get_depth", None)
            if get_depth is not None:
                with self._in_root():
                    depth = get_depth()
                views = self.obs["observation"]
                names = ("head_camera", "left_camera", "right_camera")
                if isinstance(depth, dict) and all(
                    isinstance(depth.get(k), dict)
                    and depth[k].get("depth") is not None
                    and np.size(depth[k]["depth"]) == np.prod(views[k]["rgb"].shape[:2])
                    for k in names
                ):
                    for k in names:
                        views[k]["depth"] = depth[k]["depth"]
                    self._obs_has_arrays = True
                    return
        if dirty or needs_depth:
            settings = self.env.data_type
            original = settings.copy()
            try:
                sensors = None if include_arrays else self._display_sensors()
                settings["depth"] = bool(include_arrays)
                settings["actor_segmentation"] = False
                if sensors:
                    settings["rgb"] = False
                with self._in_root():
                    obs = self._capture_display(sensors) if sensors else None
                    if obs is None:
                        obs = self.env.get_obs()
                        if sensors:
                            for key, rgb in self._display_rgb(sensors).items():
                                obs["observation"][key]["rgb"] = rgb
                    self.obs = obs
            finally:
                settings.clear()
                settings.update(original)
            self._obs_dirty = False
            self._obs_has_arrays = include_arrays

    def _endpose(self, arm):
        # All public motion targets and feedback refer to the pinch centre.
        robot = getattr(self.env, "robot", None)
        get_tcp = getattr(robot, f"get_{arm}_tcp_pose", None)
        if get_tcp is not None:
            return np.asarray(get_tcp(), dtype=float)
        self._refresh_obs(False)
        return np.asarray(self.obs["endpose"][arm + "_endpose"], dtype=float)

    def _planner_position(self, arm, tcp, quat):
        """Convert a pinch target to the pose expected by move_to_pose."""
        from scipy.spatial.transform import Rotation

        robot = getattr(self.env, "robot", None)
        get_ee = getattr(robot, f"get_{arm}_ee_pose", None)
        if get_ee is None or not hasattr(robot, f"get_{arm}_tcp_pose"):
            return tcp
        ee = np.asarray(get_ee(), dtype=float)
        rotation = Rotation.from_quat(ee[[4, 5, 6, 3]])
        offset = rotation.inv().apply(self._endpose(arm)[:3] - ee[:3])
        return tcp - Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(offset)

    def _opening(self, side):
        # get_obs reports the command, even when an object blocks closure.
        robot = self.env.robot
        entity = getattr(robot, side + "_entity")
        joint = getattr(robot, side + "_gripper")[0][0]
        index = entity.get_active_joints().index(joint)
        position = float(entity.get_qpos()[index])
        lower, upper = joint.get_limits()[0]
        closed, opened = np.clip(getattr(robot, side + "_gripper_scale"), lower, upper)
        return _measured_opening(self, position, closed, opened)

    def _gesture_frame(self, camera):
        """Read only the selected SAPIEN sensor for a gesture on a clean RGB capture."""
        if getattr(self, "_obs_dirty", False) or getattr(self, "_obs_has_arrays", True):
            return self.get_frames()[camera]
        rig = getattr(self.env, "cameras", None)
        if camera == "head":
            sensors = dict(zip(getattr(rig, "static_camera_name", ()), getattr(rig, "static_camera_list", ())))
            sensor = sensors.get("head_camera")
        else:
            sensor = getattr(rig, {"left_wrist": "left_camera", "right_wrist": "right_camera"}[camera], None)
        if not callable(getattr(sensor, "get_picture", None)):
            return self.get_frames()[camera]
        frame = self.get_frames(include_arrays=False)[camera]
        # Match the SDK's depth and alpha mask without transferring the other
        # two sensors or rendering again. The RGB crop already sets intrinsics.
        with self._in_root():
            rgba = sensor.get_picture("Color")
            position = sensor.get_picture("Position")
        h, w = frame.rgb.shape[:2]
        if rgba.shape[:2] != position.shape[:2] or rgba.shape[1] != w or rgba.shape[0] < h:
            return self.get_frames()[camera]
        top = 0 if camera == "head" else (rgba.shape[0] - h) // 2
        mask = np.clip(rgba[top : top + h, :, 3] * 255, 0, 255).astype(np.uint8)
        mm = (-position[top : top + h, :, 2] * 1000.0).astype(np.float64)
        frame.depth = (mm * (mask / 255)).astype(np.float32) / 1000.0
        return frame

    _cameras = {"head": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}

    @staticmethod
    def _control_shape(name, rgb):
        h, w = rgb.shape[:2]
        # A widescreen crop can hide the near edge of the tabletop. Keep the
        # full head sensor for RGB, measured depth and mouse coordinates.
        if name == "head" or h <= 200:
            return h, w
        return min(h, w * 10 // 16), w

    def get_frames(self, include_arrays: bool = True):
        self._refresh_obs(include_arrays)
        frames = {}
        for name, key in self._cameras.items():
            obs = self.obs["observation"][key]
            depth = (
                np.asarray(obs["depth"], dtype=np.float32).reshape(obs["rgb"].shape[:2]) / 1000.0
                if include_arrays
                else None
            )
            transform = np.eye(4)
            extrinsic = np.asarray(obs["extrinsic_cv"])
            transform[: extrinsic.shape[0], :] = extrinsic
            rgb = obs["rgb"]
            h, w = rgb.shape[:2]
            intrinsic = np.array(obs["intrinsic_cv"], dtype=float, copy=True)
            # Crop all pixel arrays together and translate the principal point.
            # Keep the native SAPIEN camera configuration and small mock frames.
            crop_h, _ = self._control_shape(name, rgb)
            top = 0 if name == "head" else (h - crop_h) // 2
            rgb, depth = (array[top : top + crop_h] if array is not None else None for array in (rgb, depth))
            intrinsic[1, 2] -= top
            calibration = CameraCalibration(name, w, crop_h, intrinsic, np.linalg.inv(transform), "opencv")
            frames[name] = CameraFrame(name, rgb, depth, None, calibration, time.time())
        return frames

    def _arm_positions(self, side):
        # The cached camera packet can predate a physics step. joint_action
        # is not an encoder interface. The SDK's final entry is the gripper.
        robot = self.env.robot
        get_joints = getattr(robot, f"get_{side}_arm_real_jointState", None)
        try:
            if not callable(get_joints):
                raise ValueError("The SDK must provide joint readings")
            readings = np.asarray(get_joints(), dtype=float)
            if readings.ndim != 1 or readings.size < 2:
                raise ValueError("Missing arm readings")
            joints = readings[:-1]
            expected = len(getattr(robot, f"{side}_arm_joints", joints))
            if len(joints) != expected or not np.isfinite(joints).all():
                raise ValueError("Invalid arm readings")
            return joints.tolist()
        except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
            self.set_e_hold(True)
            raise RuntimeError(f"Missing or invalid RoboTwin {side} joint feedback") from exc

    def _measured_links(self, side, tip=None):
        if tip is None:
            tip = self._endpose(side)[:3]
        joints = getattr(self.env.robot, side + "_arm_joints", ())
        return [np.asarray(j.global_pose.p).tolist() for j in joints if hasattr(j, "global_pose")] + [tip.tolist()]

    def get_robot_state(self):
        state = self._state()
        state.task_description = {
            "pick_dual_bottles": "Pick up both bottles on the table and place them in the target area",
            "adjust_bottle": "Pick up the bottle on the table and stand it upright",
            "click_bell": "Press the bell on the table.",
            "press_stapler": "Press the stapler.",
            "click_alarmclock": "Press the button on the alarm clock.",
            "blocks_ranking_rgb": "Arrange the red, green, and blue blocks in order",
            "move_can_pot": "Move the can next to the pot",
            "beat_block_hammer": "Pick up the hammer and tap the block",
        }.get(self.task_name, self.task_name.replace("_", " "))
        for a, arm in state.arms.items():
            pose = self._endpose(a)
            arm.eef_pos, arm.eef_quat_wxyz = tuple(pose[:3]), tuple(pose[3:])
            arm.joint_positions = self._arm_positions(a)
            arm.joint_names = [f"{a}_joint_{i}" for i in range(len(arm.joint_positions))]
            arm.gripper_open = self._opening(a)
        views = (getattr(self, "obs", None) or {}).get("observation", {})
        if all("rgb" in views.get(key, {}) for key in self._cameras.values()):
            state.meta["camera_shapes"] = {
                name: self._control_shape(name, views[key]["rgb"]) for name, key in self._cameras.items()
            }
        return self._motion_feedback(state)

    def get_state(self):
        state = self.get_robot_state()
        state.available_tasks = self.available_tasks.copy()
        for side, arm in state.arms.items():
            arm.link_positions = self._measured_links(side, np.asarray(arm.eef_pos))
        state.meta["cuda_display"] = getattr(self, "_cuda_display", False)
        state.success = bool(self.env.check_success())
        return state

    def _choose_arm(self, target_world, arm):
        return arm if arm in ("left", "right") else ("left" if target_world[0] < 0 else "right")

    def _hover_move(self, arm, target):
        """Keep an open six-axis arm away from full extension before jogging."""
        from scipy.spatial.transform import Rotation

        joints = getattr(getattr(self.env, "robot", None), arm + "_arm_joints", ())
        if len(joints) == 6 and self._opening(arm) >= 0.95:
            # Estimate the shoulder-to-wrist span from the two arm links.
            # Reserve one nominal jog for subsequent commands, before any
            # orientation is specified. The native planner must accept the pose.
            shoulder, elbow, wrist = [np.asarray(joint.global_pose.p) for joint in joints[1:4]]
            span = np.linalg.norm(shoulder - elbow) + np.linalg.norm(elbow - wrist)
            lever = np.linalg.norm(self._endpose(arm)[:3] - wrist)
            offset = target - shoulder
            x, y, z = offset
            radius = np.hypot(x, y)
            margin = min(self.STEP_SCALES_CM["med"] / 100, 0.15 * span)
            if radius > 1e-6 and lever > 1e-6 and np.hypot(radius, z + lever) > span - margin:
                # Tilt the tool toward the goal, bringing the wrist inward.
                axis = np.array([y, -x, 0.0]) / radius
                for angle in np.linspace(0.06, 0.48, 8):
                    distance = np.hypot(radius - lever * np.sin(angle), z + lever * np.cos(angle))
                    if distance <= span - margin:
                        break
                pose = Rotation.from_rotvec(angle * axis) * Rotation.from_quat([-0.5, 0.5, 0.5, 0.5])
                try:
                    return self._move_arm_to(arm, target, np.roll(pose.as_quat(), 1))
                except _UnplannedMotion:
                    pass
        return self._vertical_move(arm, target)

    def _vertical_move(self, arm, target):
        # Approach along tool X. At the reach limit the wrist may need
        # to tilt forward, keeping the pinch goal fixed.
        inclinations = (0.0, 0.24, 0.38)
        for tilt in inclinations:
            c, s = np.cos(tilt / 2), np.sin(tilt / 2)
            quat = 0.5 * np.array([c + s, s - c, c - s, c + s])
            try:
                return self._move_arm_to(arm, target, quat)
            except _UnplannedMotion:
                if tilt == inclinations[-1]:
                    raise

    def _settle_arm(self, arm, goal, quat, remaining):
        """Close a small residual only after the planner accepts a pose."""
        from scipy.spatial.transform import Rotation

        robot = self.env.robot
        pose = self._endpose(arm)
        delta = goal - pose[:3]
        desired = Rotation.from_quat(np.roll(quat, -1))
        current = Rotation.from_quat(np.roll(pose[3:], -1))
        angular = (desired * current.inv()).as_rotvec()
        error = np.linalg.norm(delta)
        if error > 0.012 or np.linalg.norm(angular) > 0.08:
            return True
        joints = getattr(robot, arm + "_arm_joints")
        # SAPIEN's revolute joints rotate about joint-local X. Build the
        # geometric Jacobian at the measured pinch point, in world axes.
        frames = [joint.global_pose for joint in joints]
        axes = Rotation.from_quat([np.roll(frame.q, -1) for frame in frames]).as_matrix()[:, :, 0]
        radii = pose[:3] - np.array([frame.p for frame in frames])
        jac = np.column_stack((np.cross(axes, radii), axes)).T
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0003 * np.eye(6), np.r_[delta, angular])
        measured = np.asarray(self._arm_positions(arm))
        limits = np.array([joint.get_limits()[0] for joint in joints])
        target = np.clip(measured + np.clip(dq, -0.024, 0.024), *limits.T)
        done = (error < 0.0002 and np.linalg.norm(angular) < np.deg2rad(0.1)) or remaining == 1
        # Brief, speed-limited drive corrections, ending every tick at rest.
        velocity = np.clip(45 * (target - measured), -0.55, 0.55)
        for i in range(5):
            robot.set_arm_joints(target, velocity if i < 4 and not done else np.zeros_like(target), arm)
            self.env.scene.step()
        return done

    def _move_arm_to(self, arm_name, pos_xyz, quat_wxyz=None):
        quat = self._endpose(arm_name)[3:] if quat_wxyz is None else np.asarray(quat_wxyz, dtype=float)
        pos_xyz = np.asarray(pos_xyz, dtype=float)
        wrist = self._planner_position(arm_name, pos_xyz, quat)
        with self._in_root():
            self.env.plan_success = True
            try:
                # In streaming mode _capture_dense_steps intercepts this move.
                # A rejected plan must never silently advance to closing.
                action = self.env.move_to_pose(self._ArmTag(arm_name), np.r_[wrist, quat])
                if self.env.move(action) is False:
                    raise _UnplannedMotion("RoboTwin could not plan the requested tool pose")
            finally:
                self.env.plan_success = True
            if hasattr(getattr(self.env, "robot", None), arm_name + "_arm_joints"):
                if self._realtime_stream:
                    self._rt_steps.append(dict(settle=(arm_name, pos_xyz, quat), remaining=8))
                else:
                    for remaining in range(8, 0, -1):
                        if self._settle_arm(arm_name, pos_xyz, quat, remaining):
                            break
            if not getattr(self, "_realtime_stream", False):
                self.obs = self.env.get_obs()
                self.step_index += 1
        return float(np.linalg.norm(pos_xyz - self._endpose(arm_name)[:3]))

    def click_steer(self, camera, u, v, arm=None, direct=True, *, track=False):
        frame = self._gesture_frame(camera)
        target, depth = camera_target(frame, u, v)
        a = self._choose_arm(target, arm)
        tracker = self._approach_tracker(track, frame, u, v, target, a)
        self._active_arm = a
        before = self._endpose(a)[:3].copy()
        blocked = self._e_hold or not self._click_to_steer
        dry = self._dry_run or not self._armed
        goal = self._approach(target)
        residual = float(np.linalg.norm(goal - before))
        if not blocked and not dry:
            result = self._run_or_queue(lambda: self._hover_move(a, goal))
            if tracker:
                # SAPIEN must finish each accepted joint path before replanning.
                def follow():
                    if self._refine_approach(tracker, goal):
                        self._hover_move(a, goal)
                        if tracker.updates < 2:
                            self._rt_fns.insert(0, follow)

                self._rt_fns.append(follow)
            if result is not None:
                residual = result
        after = self._endpose(a)[:3]
        self.target_world_pos[a] = target.tolist()
        self.last_command = "click"
        self.last_delta_cm = tuple((after - before) * 100)
        return ClickSteerResult(
            not blocked,
            camera,
            u,
            v,
            depth,
            target.tolist(),
            before.tolist(),
            after.tolist(),
            (goal - before).tolist(),
            (after - before).tolist(),
            self._arm_positions(a),
            residual,
            int(not blocked and not dry),
            dry,
            "Blocked" if blocked else "OK",
        )

    def _delta_move(self, dx_m, dy_m, dz_m, dyaw_deg, dpitch_deg, droll_deg, arm):
        from scipy.spatial.transform import Rotation

        a = self._arm(arm)
        if not self._e_hold and self._armed and not self._dry_run:

            def jog():
                pose = self._endpose(a)
                target, rotation = self._start_jog(
                    a, pose[:3], pose[3:], [dx_m, dy_m, dz_m], [droll_deg, dpitch_deg, dyaw_deg]
                )
                quat = Rotation.from_matrix(rotation).as_quat()
                try:
                    return self._move_arm_to(a, target, quat[[3, 0, 1, 2]])
                except _UnplannedMotion:
                    # Only a large translation with open fingers may relax
                    # the tilt. Keep the pinch fixed and ask the planner again.
                    if (
                        any((dyaw_deg, dpitch_deg, droll_deg))
                        or np.linalg.norm(target - pose[:3]) < 0.02
                        or rotation[2, 0] > -np.cos(0.60)
                        or self._opening(a) < 0.95
                    ):
                        raise
                    shoulder = getattr(self.env.robot, a + "_arm_joints")[0].global_pose.p
                    dx, dy = (target - shoulder)[:2]
                    reach = np.hypot(dx, dy)
                    if reach < 1e-6:
                        raise
                    axis = np.array([dy, -dx, 0.0]) / reach
                    for tilt in (0.12, 0.24, 0.36, 0.48):
                        candidate = Rotation.from_rotvec(tilt * axis) * Rotation.from_matrix(rotation)
                        if candidate.as_matrix()[2, 0] > -np.cos(0.70):
                            break
                        try:
                            return self._move_arm_to(a, target, np.roll(candidate.as_quat(), 1))
                        except _UnplannedMotion:
                            continue
                    raise

            self._run_or_queue(jog)
        return {"ok": not self._e_hold}

    def _gripper(self, arm, opened):
        with self._in_root():
            self.env.plan_success = True
            action = self.env.open_gripper if opened else self.env.close_gripper
            self._queue_action_tuple(lambda: action(self._ArmTag(arm)))
            self._grip_commands[arm] = "open" if opened else "closed"
            if not getattr(self, "_realtime_stream", False):
                self.obs = self.env.get_obs()
        if not getattr(self, "_realtime_stream", False):
            self.step_index += 1

    def _pick(self, target, arm):
        for fn in (
            lambda: self._gripper(arm, True),
            lambda: self._vertical_move(arm, target + [0, 0, 0.09]),
            lambda: self._vertical_move(arm, target),
            lambda: self._gripper(arm, False),
            lambda: self._vertical_move(arm, target + [0, 0, 0.15]),
        ):
            self._run_or_queue(fn)

    @staticmethod
    def _approach(target):
        return np.asarray(target) + [0, 0, 0.09]

    def _place(self, destination, a):
        for fn in (
            lambda: self._vertical_move(a, destination + [0, 0, 0.15]),
            lambda: self._vertical_move(a, destination + [0, 0, 0.06]),
            lambda: self._gripper(a, True),
            lambda: self._vertical_move(a, destination + [0, 0, 0.15]),
        ):
            self._run_or_queue(fn)

    def execute_macro(self, macro, arm=None):
        if self._e_hold:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        a = self._arm(arm)
        self.last_command = macro
        if macro == "reset":
            self.reset()
        elif macro in ("ready", "home", "retract"):
            pose = self.initial_endposes[a]
            self._run_or_queue(lambda: self._move_arm_to(a, pose[:3], pose[3:]))
        elif macro in ("close", "grasp", "open", "release"):
            self._run_or_queue(lambda: self._gripper(a, macro in ("open", "release")))
        elif macro == "grasp_lift":
            self._pick(np.asarray(self.target_world_pos.get(a, self._endpose(a)[:3])), a)
        else:
            raise ValueError("Unknown macro: " + macro)
        return {"ok": True}

    def double_pick(self, camera, u, v, arm=None):
        if self._e_hold or not self._click_to_steer:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        target = self._grasp_target(self._gesture_frame(camera), u, v)
        a = self._choose_arm(target, arm)
        self._active_arm = a
        self.target_world_pos[a] = target.tolist()
        self.last_command = "double_pick"
        self._pick(target, a)
        return {"ok": True}

    def drag_pick_place(self, camera, u1, v1, u2, v2, arm=None):
        if self._e_hold or not self._click_to_steer:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        frame = self._gesture_frame(camera)
        source = self._grasp_target(frame, u1, v1)
        destination, _ = camera_target(frame, u2, v2)
        a = self._choose_arm(source, arm)
        self._active_arm = a
        self.target_world_pos[a] = destination.tolist()
        self._pick(source, a)
        self._place(destination, a)
        self.last_command = "drag_pick_place"
        return {"ok": True}

    def close(self):
        env, self.env = self.env, None
        if env is not None:
            with self._in_root():
                close_env = getattr(env, "close_env", None)
                if callable(close_env):
                    close_env()
                else:
                    env.close()


_ROBODOJO_SIM_APP = None


class RealRoboDojoAdapter(NativeSimAdapter):
    backend = "real-isaac"
    engine_label = "ROBODOJO · ISAAC SIM"
    available_tasks = ["stack_blocks", "put_bottles_into_dustbin", "align_blocks"]
    # The symmetric grasp rotated 180 degrees around tool X forces a
    # wrist flip from home. Keep the jaw axis aligned with its initial pose.
    _R_DOWN = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])

    def __init__(self, task_name=None, robodojo_root=None, seed=0, **kwargs):
        import argparse
        import importlib
        import importlib.util
        import types
        from pathlib import Path
        from importlib.machinery import ModuleSpec

        global _ROBODOJO_SIM_APP
        root = robodojo_root or os.environ.get("ROBODOJO_ROOT") or Path.cwd() / "third_party" / "RoboDojo"
        try:
            importlib.import_module("isaaclab")
            if not Path(root).is_dir():
                raise RuntimeError("RoboDojo directory missing; set ROBODOJO_ROOT")
        except ImportError as exc:
            raise ImportError("RoboDojo/IsaacLab not installed") from exc
        sys.modules.setdefault("hid", types.ModuleType("hid"))
        self.robodojo_root = Path(root).resolve()
        if str(self.robodojo_root) not in sys.path:
            sys.path.insert(0, str(self.robodojo_root))
        if importlib.util.find_spec("curobo") is None:
            for name, symbols in {
                "curobo": (),
                "curobo.batch_motion_planner": ("BatchMotionPlanner", "MotionPlannerCfg"),
                "curobo.inverse_kinematics": ("InverseKinematics", "InverseKinematicsCfg"),
                "curobo.motion_planner": ("MotionPlanner",),
                "curobo.runtime": (),
                "curobo.types": ("DeviceCfg", "GoalToolPose", "JointState", "Pose", "ToolPoseCriteria"),
            }.items():
                module = types.ModuleType(name)
                module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
                module.__path__ = []
                for symbol in symbols:
                    setattr(module, symbol, type(symbol, (), {}))
                sys.modules[name] = module
                parent, _, child = name.rpartition(".")
                if parent:
                    setattr(sys.modules[parent], child, module)
        # Cache virtualenv versions before AppLauncher adds omni.kit.pip_archive to sys.path.
        try:
            importlib.import_module("anyio._backends._asyncio")
            importlib.import_module("httpx")
        except ImportError:
            pass
        self._interactive = _interactive_profile("ROBODOJO")
        self._fast_finish = self._interactive and os.getenv("ANYRUA_ROBODOJO_FAST_FINISH") == "1"
        from env.camera_manager.capture import render_sync

        self._render_sync = render_sync
        if _ROBODOJO_SIM_APP is None:
            from isaaclab.app import AppLauncher

            parser = argparse.ArgumentParser()
            AppLauncher.add_app_launcher_args(parser)
            args_cli = parser.parse_args(
                [
                    "--headless",
                    "--enable_cameras",
                    "--kit_args",
                    "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
                    + (" --enable isaacsim.asset.gen.conveyor" if os.getenv("ANYRUA_LIVE_PHYSICS") == "1" else ""),
                ]
            )
            if self._interactive:
                # One scene needs a small worker pool. Kit otherwise sizes
                # both schedulers for the whole machine on shared GPU hosts.
                cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
                threads = min(cpus or 1, 8)
                args_cli.kit_args += (
                    f" --/plugins/carb.tasking.plugin/threadCount={threads}"
                    f" --/plugins/omni.tbb.globalcontrol/maxThreadCount={threads}"
                )
            render_sync.add_zero_delay_kit_args(args_cli)
            _ROBODOJO_SIM_APP = AppLauncher(args_cli).app
        import omni.physx
        from pxr import PhysxSchema

        for suffix in ("interface", "simulation_interface"):
            if not hasattr(omni.physx, "acquire_physx_" + suffix):
                setattr(omni.physx, "acquire_physx_" + suffix, getattr(omni.physx, "get_physx_" + suffix))
        for name in (
            "PhysxDeformableBodyAPI",
            "PhysxDeformableSurfaceAPI",
            "PhysxDeformableBodyMaterialAPI",
            "PhysxParticleSetAPI",
            "PhysxParticleSystem",
        ):
            if not hasattr(PhysxSchema, name):
                setattr(PhysxSchema, name, getattr(PhysxSchema, "PhysxVehicleAPI", object))
        self._default_seed = int(seed)
        self.env = self.obs_mgr = self.seed_mgr = self._loaded_task = self._cached_obs = None
        self._obs_dirty = True
        self._realtime_stream = False
        self._rt_ops = []
        self._active_chunk_id = 0
        self._score, self._success = 0.0, False
        self._home_q, self._pinch_local = {}, {}
        super().__init__("robodojo", task_name or self.available_tasks[0])

    def reset(self, seed=None, task_name=None):
        import importlib
        from omegaconf import OmegaConf
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_randomization, process_config
        from env.observation_manager.obs_manager import ObsManager
        from env.seed_manager.seed_manager import SeedManager

        self._rt_ops.clear()
        self._score, self._success, self._active_chunk_id = 0.0, False, 0
        name = task_name or self.task_name
        if not name.isidentifier():
            raise ValueError("Invalid RoboDojo task name")
        seed_val = self._default_seed if seed is None else int(seed)
        if self.env is None or self._loaded_task != name:
            registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
            canonical, task_cls = registry.load_task_class(name)
            eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
            eval_cfg.update(dict(task_name=canonical, num_envs=1, device_id=0, seed=seed_val))
            for key in ("depth", "intrinsic_matrix", "extrinsic_matrix"):
                eval_cfg["observation"]["vision"][key] = True

            def config(key):
                return load_yaml(os.path.join(ENV_CONFIG_PATH, key, eval_cfg["config"][key] + ".yml"))

            cam_cfg, robot_cfg = config("camera"), config("robot")
            for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                if cam in cam_cfg.get("annotator", {}):
                    cam_cfg["annotator"][cam]["distance_to_image_plane_capture"] = dict(
                        type="distance_to_image_plane", device="cpu"
                    )
            for robot in robot_cfg.get("robots", []):
                robot["need_planner"] = False
            env_cfg = OmegaConf.create(
                dict(
                    sim=config("sim"),
                    scene=config("scene"),
                    camera=cam_cfg,
                    robot=robot_cfg,
                    task_env=load_yaml(
                        registry.task_config_path(str(self.robodojo_root / "task" / BENCHMARK / "config"), canonical)
                    ),
                    eval_cfg=eval_cfg,
                )
            )
            OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
            env_cfg = process_randomization(env_cfg)
            env_cfg, _ = process_config(env_cfg, task_name=canonical)
            OmegaConf.update(env_cfg, "camera.default_frequency", 25, force_add=True)
            env_cfg.sim.seed = [seed_val]
            if self._interactive:
                # Keep camera geometry, transparency and native physics settings.
                OmegaConf.update(
                    env_cfg,
                    "sim.render",
                    dict(
                        rendering_mode="performance",
                        enable_reflections=False,
                        enable_global_illumination=False,
                        antialiasing_mode="FXAA",
                        enable_dlssg=False,
                    ),
                    force_add=True,
                )
            self.env = task_cls(env_cfg, _ROBODOJO_SIM_APP)
            self.obs_mgr = ObsManager(
                num_envs=1,
                # The control and telemetry paths sample the articulation directly.
                obs_config=dict(eval_cfg["observation"], robot=dict(joint_states=False, world_ee_state=False))
                if self._interactive
                else eval_cfg["observation"],
                dt=env_cfg.sim.dt,
                task_name=canonical,
                description_cfg=eval_cfg.get("description", {}),
            )
            self.seed_mgr = SeedManager(env_cfg.eval_cfg)
            self.seed_mgr.init_eval()
        self.task_name = name
        self.env.env_seeds, self.env.success, self.env.end_flag = [seed_val], [True], [False]
        self.env.scene_manager.layout_manager.set_saved_layout(0, self.seed_mgr.get_seed_scene_info(seed_val))
        self.env.reset(seed=[seed_val])
        # Some language tasks create the instruction during the first reset.
        # Attach the official observer only after the scene exists.
        if self._loaded_task != name:
            self.obs_mgr.initialize(self.env)
            self._loaded_task = name
        else:
            self.obs_mgr.reset()
        # Use only the public short instruction from the observation API.
        # The separate detailed instruction may include scoring information.
        instructions = getattr(self.obs_mgr, "instruction", None)
        self._task_instruction = instructions[0] if instructions and isinstance(instructions[0], str) else ""
        self.env.scene_manager.apply_saved_poses(env_idx_list=[0])
        for _ in range(10):
            self._render_once()
        for i in range(40):
            self.env.sim_step()
            if (i + 1) % 10 == 0:
                self._render_once()
                self.obs_mgr.get_obs()
        self.env.robot_manager.set_origin_endpose()
        self.env.robot_manager.set_robot_init_state()
        self.env.reward_manager.init_state()
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        for side in ("left", "right"):
            robot, art = self._arm_pair(side)
            self._home_q[side] = self._numpy(art.data.joint_pos[0, robot.arm_joint_indices]).copy()
            self._pinch_local[side] = np.array([float(robot.gripper_bias), 0.0, 0.0])
        self._obs_dirty = True
        self._refresh_obs()
        return self._reset_state()

    @staticmethod
    def _numpy(value):
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

    def _arm_pair(self, side):
        manager = self.env.robot_manager
        idx = 0 if side == "left" else 1
        robot = manager.robot_list[idx]
        articulations = getattr(manager, "robot_key", None)
        if isinstance(articulations, (list, tuple)):
            return robot, articulations[idx]
        return robot, self.env.scene[robot.robot_key]

    def _pinch_pose(self, side):
        from scipy.spatial.transform import Rotation

        _, art = self._arm_pair(side)
        idx = art.body_names.index("link6")
        quat = self._numpy(art.data.body_link_quat_w[0, idx])
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        return self._numpy(art.data.body_link_pos_w[0, idx]) + rotation @ self._pinch_local[side], quat

    def _render_once(self):
        """Render without nesting Isaac Sim's async engine in a running loop."""
        if hasattr(self.env, "sim") and hasattr(self.env.sim, "render"):
            self.env.sim.render()
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.env.render()

    _cameras = {"head": "cam_head", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}

    @staticmethod
    def _control_shape(name, color):
        h, w = color.shape[:2]
        return (min(h, w * (9 if name == "head" else 10) // 16) if h > 200 else h, w)

    def _render_capture(self):
        # Only a changed dispatcher stamp in zero-delay mode certifies that
        # reading depth later will refer to exactly the picture we displayed.
        sync = getattr(self, "_render_sync", None)
        stamp = getattr(sync, "dispatcher_time", None)
        before = stamp() if stamp and getattr(sync, "zero_delay_active", lambda: False)() else None
        self._render_once()
        after = stamp() if before is not None else None
        return after is not None and after != before

    @classmethod
    def _crop(cls, name, color):
        h, _ = cls._control_shape(name, color)
        top = (color.shape[0] - h) // 2
        if name == "head":
            top = min(50, top)
        return slice(top, top + h)

    @staticmethod
    def _resize_wrist(rgb):
        try:
            import cv2

            return cv2.resize(rgb, (320, 200), interpolation=cv2.INTER_AREA)
        except ImportError:
            from PIL import Image

            return np.asarray(Image.fromarray(rgb).resize((320, 200), Image.Resampling.LANCZOS))

    def stream_rgb(self):
        """Read only RGB for a live worker packet. Never reuse old depth or extrinsics."""
        if not self._interactive or not self._obs_dirty or getattr(self, "_preview_disabled", False):
            return None
        capture = getattr(self.env, "capture_manager", None)
        cameras = getattr(capture, "tiled_cameras", None)
        names = getattr(getattr(self.env, "camera_manager", None), "camera_names", None)
        if not cameras or not names or not set(self._cameras.values()).issubset(names[0]):
            return None
        self._preview_current = self._render_capture()
        self._obs_dirty = False
        self._obs_has_arrays = False
        try:
            images = {}
            for name, key in self._cameras.items():
                index = names[0].index(key)
                buf = capture._output_buffers[index]["rgb"]
                raw, _ = cameras[index].get_data("rgb", out=buf)
                image = raw.numpy()[0]
                if image.ndim != 3 or image.shape[-1] not in (3, 4) or image.dtype != np.uint8:
                    raise ValueError("Unexpected RGB camera buffer")
                image = image[self._crop(name, image)]
                if name != "head" and image.shape[1] > 360:
                    image = self._resize_wrist(image)
                images[name] = image[..., :3]
            return images
        except (AttributeError, ImportError, RuntimeError, TypeError, ValueError, KeyError, IndexError):
            # SDKs with a different capture API can read the same render
            # through the full observation manager.
            self._preview_disabled = True
            return None

    def _refresh_obs(self, include_arrays: bool = True):
        preview = getattr(self, "_preview_current", None)
        if (
            self._obs_dirty
            or preview is not None
            or self._cached_obs is None
            or (include_arrays and not getattr(self, "_obs_has_arrays", True))
        ):
            if self._obs_dirty or preview is None or (include_arrays and not preview):
                delivered = self._render_capture()
            else:
                delivered = preview
            if include_arrays and not delivered and (self._obs_dirty or self._cached_obs is None):
                self._render_once()
            obs = self.obs_mgr.get_obs()[0]
            views = obs.get("vision", {})
            self._obs_has_arrays = include_arrays or (
                delivered
                and all(
                    name in views
                    and views[name].get("depth") is not None
                    and np.size(views[name]["depth"]) == np.prod(views[name]["color"].shape[:2])
                    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                )
            )
            self._cached_obs = obs
            self._preview_current = None
            self._obs_dirty = False

    def get_frames(self, include_arrays: bool = True):
        self._refresh_obs(include_arrays)
        frames = {}
        for name, key in self._cameras.items():
            vis = self._cached_obs["vision"][key]
            rgb = np.asarray(vis["color"], dtype=np.uint8)
            depth = None
            if include_arrays:
                depth = np.asarray(vis["depth"], dtype=np.float32).reshape(rgb.shape[:2]).copy()
                depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
            intrinsic = np.array(vis["intrinsic_matrix"], dtype=float, copy=True)
            extrinsic = np.array(vis["extrinsic_matrix"], dtype=float, copy=True)
            crop = self._crop(name, rgb)
            intrinsic[1, 2] -= crop.start
            rgb, depth = rgb[crop], depth[crop] if depth is not None else None
            crop_h, w = rgb.shape[:2]
            if not include_arrays and name != "head" and w > 360:
                rgb = self._resize_wrist(rgb)
                intrinsic[0, :] *= 320 / w
                intrinsic[1, :] *= 200 / crop_h
                w, crop_h = 320, 200
            calibration = CameraCalibration(name, w, crop_h, intrinsic, extrinsic, "opengl")
            frames[name] = CameraFrame(
                name,
                rgb,
                depth,
                None,
                calibration,
                time.time(),
            )
        return frames

    def _measured_links(self, side, tip=None):
        if tip is None:
            tip = self._pinch_pose(side)[0]
        _, art = self._arm_pair(side)
        positions = self._numpy(art.data.body_link_pos_w[0])
        return [
            positions[art.body_names.index(n)].tolist() for n in ("base_link", "link2", "link3", "link5", "link6")
        ] + [tip.tolist()]

    def get_robot_state(self):
        state = self._state()
        state.task_description = getattr(self, "_task_instruction", "") or {
            "stack_blocks": "Stack the three blocks into one tower.",
            "align_blocks": "Align the blocks in a straight row.",
            "put_bottles_into_dustbin": "Put the bottles into the dustbin.",
        }.get(self.task_name, self.task_name.replace("_", " "))
        for side in ("left", "right"):
            robot, art = self._arm_pair(side)
            arm = state.arms[side]
            pos, quat = self._pinch_pose(side)
            arm.eef_pos = tuple(float(x) for x in pos)
            arm.eef_quat_wxyz = tuple(float(x) for x in quat)
            joints = self._numpy(art.data.joint_pos[0])
            arm.joint_positions = joints[list(robot.arm_joint_indices)].tolist()
            arm.joint_names = [art.joint_names[i] for i in robot.arm_joint_indices]
            grip = float(joints[robot.gripper_joint_indices[0]])
            low, high = robot.gripper_scale
            closed, opened = (low, high) if robot.gripper_move["sign"] == 1 else (high, low)
            arm.gripper_open = _measured_opening(self, grip, closed, opened)
        # Wrist previews may be downsampled. Pointer coordinates always
        # address the calibrated crop used by get_frames(include_arrays=True).
        if self._cached_obs is not None:
            views = self._cached_obs["vision"]
            state.meta["camera_shapes"] = {
                name: self._control_shape(name, views[key]["color"]) for name, key in self._cameras.items()
            }
        return self._motion_feedback(state)

    def get_state(self):
        state = self.get_robot_state()
        state.available_tasks = self.available_tasks
        for side, arm in state.arms.items():
            arm.link_positions = self._measured_links(side, np.asarray(arm.eef_pos))
        state.success = bool(self._success)
        state.meta["robodojo_score"] = float(self._score)
        state.meta["fast_finish"] = getattr(self, "_fast_finish", False)
        return state

    def _target_rotation(self, side, pinch_target_w):
        base_xy = np.array([-0.30, -0.45]) if side == "left" else np.array([0.30, -0.45])
        reach = float(np.linalg.norm(np.asarray(pinch_target_w)[:2] - base_xy))
        tilt = float(np.clip((reach - 0.30) * 2.6, 0.0, 0.45))
        c, s = np.cos(tilt), np.sin(tilt)
        R_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        return R_x @ self._R_DOWN

    @staticmethod
    def _tip_jacobian(jac, offset):
        return np.vstack((jac[:3] + np.cross(jac[3:].T, offset).T, jac[3:]))

    @staticmethod
    def _ik_reached(tip_error, angular, pos_tol, approach):
        aligned = np.linalg.norm(angular[:2]) < 0.06 if approach else np.linalg.norm(angular) < np.deg2rad(0.25)
        return np.linalg.norm(tip_error) < pos_tol and aligned

    def _measured_goal(self, op):
        from scipy.spatial.transform import Rotation

        pos, quat = self._pinch_pose(op["side"])
        target = op.get("rotation")
        if target is None:
            target = self._target_rotation(op["side"], op["target"])
        measured = Rotation.from_quat(np.roll(quat, -1))
        angular = (Rotation.from_matrix(target) * measured.inv()).as_rotvec()
        return self._ik_reached(op["target"] - pos, angular, op["tol"], op["kind"] == "move")

    def _manual_feedback(self, op):
        if not (
            getattr(self, "_interactive", False)
            and self._realtime_stream
            and (op["kind"] == "jog" or op.get("manual"))
            and not op.get("tracker")
        ):
            return None
        # Decide at execution, after any earlier gripper command. Keep the
        # original drive for closed grippers and scripted manipulation.
        if "feedback" not in op:
            opening = self.get_robot_state().arms[op["side"]].gripper_open
            op["feedback"] = {} if opening >= 0.95 else None
        return op["feedback"]

    @staticmethod
    def _tip_drive(tip_error, feedback):
        if feedback is None:
            return 1.25 * tip_error
        # Discrete damping at a fixed two-physics-step interval. The first
        # sample has zero derivative, including after a long-range transit.
        previous = feedback.get("previous", tip_error)
        feedback["previous"] = tip_error.copy()
        travel = previous - tip_error
        drive = 1.35 * tip_error - 0.65 * travel
        if feedback.get("brake"):
            # Only damp rapid progress along the remaining path. Preserve
            # transverse corrections and ignore motion away from the goal.
            direction = tip_error / max(float(np.linalg.norm(tip_error)), 1e-7)
            closing = float(travel @ direction)
            drive -= 1.1 * max(0.0, closing - 0.006) * direction
        return drive

    def _step_ik_once(self, side, pinch_target_w, pos_tol=0.0045, *, rotation_goal=None, feedback=None):
        import torch
        from scipy.spatial.transform import Rotation

        robot, art = self._arm_pair(side)
        idx = art.body_names.index("link6")
        quat = self._numpy(art.data.body_link_quat_w[0, idx])
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        R_des = self._target_rotation(side, pinch_target_w) if rotation_goal is None else rotation_goal
        link6_target = np.asarray(pinch_target_w) - R_des @ self._pinch_local[side]
        error = link6_target - self._numpy(art.data.body_link_pos_w[0, idx])
        angular = Rotation.from_matrix(R_des @ rotation.T).as_rotvec()
        # Measure the tool itself. An offset finger centre can still be moving
        # after the wrist reaches the commanded link position.
        tip_error = error + (R_des - rotation) @ self._pinch_local[side]
        if self._ik_reached(tip_error, angular, pos_tol, rotation_goal is None):
            return True
        jac = self._numpy(art.root_physx_view.get_jacobians()[0, idx - 1 if art.is_fixed_base else idx, :6, :6])
        # Control the pinch centre directly during jogs and the terminal
        # approach. Keep the native long-range wrist controller for transit.
        fine = rotation_goal is not None or np.linalg.norm(tip_error) < 0.018
        if fine:
            jac = self._tip_jacobian(jac, rotation @ self._pinch_local[side])
            linear = self._tip_drive(tip_error, feedback)
        else:
            if feedback is not None:
                feedback.clear()
            linear = 3.8 * error
        angular_gain = 1.25 if rotation_goal is not None else np.array([2.4, 2.4, 0.7])
        velocity = np.concatenate([np.clip(linear, -0.028, 0.028), np.clip(angular * angular_gain, -0.28, 0.28)])
        damping = 0.001 if fine else 0.014
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), velocity)
        q = self._numpy(art.data.joint_pos[0, robot.arm_joint_indices]) + np.clip(dq, -0.09, 0.09)
        art.set_joint_position_target(
            torch.as_tensor(np.asarray(q, dtype=np.float32)[None], device=art.device, dtype=torch.float32),
            joint_ids=robot.arm_joint_indices,
        )
        for _ in range(2 if fine and feedback is not None else 3):
            self.env.sim_step(render=False)
            self._emit_pose()
        return False

    def _interpolate_joints(self, side, op, gripper=False):
        import torch

        robot, art = self._arm_pair(side)
        indices = robot.gripper_joint_indices if gripper else robot.arm_joint_indices
        if "start_q" not in op:
            op["start_q"] = self._numpy(art.data.joint_pos[0, indices]).copy()
        if gripper:
            low, high = robot.gripper_scale
            fraction = op["target"] if robot.gripper_move["sign"] == 1 else 1 - op["target"]
            target = np.full(len(indices), low + fraction * (high - low))
        else:
            target = self._home_q[side]
        op["step"] = op.get("step", 0) + 1
        fraction = min(1.0, op["step"] / op["total_steps"])
        fraction = fraction * fraction * (3 - 2 * fraction)
        q = op["start_q"] + fraction * (target - op["start_q"])
        art.set_joint_position_target(
            torch.as_tensor(np.asarray(q, dtype=np.float32)[None], device=art.device, dtype=torch.float32),
            joint_ids=indices,
        )
        for _ in range(2):
            self.env.sim_step(render=False)
            self._emit_pose()
        return op["step"] >= op["total_steps"]

    def _step_gripper_once(self, side, target_open, op):
        op["target"] = target_open
        return self._interpolate_joints(side, op, True)

    def _step_home_once(self, side, op):
        return self._interpolate_joints(side, op)

    def evaluate_episode(self) -> bool:
        """Run RoboDojo's final predicates after the last command and settling."""
        if self._rt_ops:
            raise RuntimeError("Cannot score an episode while motion is pending")
        reward = self.env.reward_manager.get_reward(final_check=True, env_idx_list=[0])
        self._success = bool(len(reward) and reward[0] > 0.99)
        return self._success

    def _update_reward(self):
        manager = self.env.reward_manager
        manager.step(env_idx_list=[0])
        rew = manager.get_reward(final_check=False, env_idx_list=[0])
        self._success = bool(len(rew) and rew[0] > 0.99)
        score = manager.get_score(reward_lst=rew) if hasattr(manager, "get_score") else [0.0]
        self._score = float(score[0]) if len(score) else 0.0

    def set_realtime_stream(self, enabled):
        self._realtime_stream = bool(enabled)
        if not enabled:
            self._rt_ops.clear()

    def set_e_hold(self, hold):
        super().set_e_hold(hold)
        if hold:
            self._rt_ops.clear()

    def rtc_status(self):
        return dict(
            hz=20.0,
            queue_depth=len(self._rt_ops),
            active_chunk_id=self._active_chunk_id,
            fixed_prefix=0,
            blend_horizon=0,
            mode="ik",
            current_tick=self.step_index,
        )

    def step_idle_physics(self):
        if self._e_hold or not self._armed or self._dry_run or self._rt_ops:
            return False
        # Advance the world without issuing an arm command. Keep this separate
        # from the action queue so that consumers can still detect completion.
        for _ in range(10):
            self.env.sim_step(render=False)
        self.step_index += 1
        self._obs_dirty = True
        return True

    def step_rtc_tick(self):
        if self._e_hold or not self._armed or self._dry_run or not self._rt_ops:
            return False
        op = self._rt_ops[0]
        if op["kind"] == "resolve":
            self._rt_ops.pop(0)
            tail, self._rt_ops = self._rt_ops, []
            self._resolving_srl = True
            try:
                op["fn"]()
            finally:
                self._resolving_srl = False
                self._rt_ops.extend(tail)
            return True
        if op.get("tracker") and self.step_index % 3 == 0 and op["remaining"] < op["total_steps"]:
            self._refine_approach(op["tracker"], op["target"])
        feedback = self._manual_feedback(op)
        # Get the first image out sooner on a long manual command. Keep
        # micro adjustments in one tick whenever the measured pose allows.
        budget = 4 if op["kind"] == "settle" else 3
        if feedback is not None and op["remaining"] == op["total_steps"]:
            if op["kind"] == "move":
                budget = 1
                op["tol"] = min(op["tol"], 0.0005)
            elif op["kind"] == "jog" and np.linalg.norm(op["target"]) > 0.006:
                budget = 1
                feedback["brake"] = True
                op["tol"] = min(op["tol"], 0.0003)
        done = False
        while budget:
            budget -= 1
            if op["kind"] == "jog":
                if "rotation" not in op:
                    position, quat = self._pinch_pose(op["side"])
                    op["target"], op["rotation"] = self._start_jog(
                        op["side"], position, quat, op["target"], op["angles"]
                    )
                done = self._step_ik_once(
                    op["side"], op["target"], pos_tol=op["tol"], rotation_goal=op["rotation"], feedback=feedback
                )
            elif op["kind"] == "move":
                done = self._step_ik_once(op["side"], op["target"], pos_tol=op.get("tol", 0.0045), feedback=feedback)
            elif op["kind"] == "grip":
                done = self._step_gripper_once(op["side"], op["target"], op)
            elif op["kind"] == "home":
                done = self._step_home_once(op["side"], op)
            else:
                self.env.sim_step(render=False)
            op["remaining"] -= 1
            done = done or op["remaining"] <= 0
            if done:
                self._rt_ops.pop(0)
                break
            # Avoid a camera barrier just before the goal. Finish at most
            # one extra batch of fine corrections. Keep the same measured
            # stopping checks, total IK budget and per-step pose feedback.
            if (
                not budget
                and getattr(self, "_fast_finish", False)
                and feedback is not None
                and feedback.get("brake")
                and not op.get("finishing")
            ):
                position, _ = self._pinch_pose(op["side"])
                if np.linalg.norm(op["target"] - position) < 0.0025 and not self._measured_goal(op):
                    op["finishing"] = True
                    budget = 3
        # IK checks before driving. If the final substep reached the goal,
        # avoid spending another full camera tick on a stationary pose.
        if not done and op["kind"] in ("move", "jog") and not op.get("tracker") and self._measured_goal(op):
            self._rt_ops.pop(0)
            done = True
        self._obs_dirty = True
        self.step_index += 1
        if done or self.step_index % 4 == 0:
            self._update_reward()
        return True

    def _enqueue_ops(self, ops):
        if self._e_hold or self._dry_run or not self._armed:
            return
        self._rt_ops.extend(ops)
        self._active_chunk_id += 1
        if self._realtime_stream:
            if not getattr(self, "_resolving_srl", False):
                self.step_rtc_tick()
        else:
            while self.step_rtc_tick():
                pass
            self._update_reward()

    @staticmethod
    def _op(kind, side, target=None, *, tol=0.0045, steps=None):
        if steps is None:
            steps = {"move": 64, "grip": 12, "home": 28, "settle": 20}[kind]
        return dict(kind=kind, side=side, target=target, remaining=steps, total_steps=steps, tol=tol)

    def _choose_arm(self, point_w, arm=None):
        return arm if arm in ("left", "right") else "left" if point_w[0] < 0 else "right"

    def click_steer(self, camera, u, v, arm=None, direct=True, *, track=False):
        frame = self.get_frames()[camera]
        target, depth = camera_target(frame, u, v)
        side = self._choose_arm(target, arm)
        tracker = self._approach_tracker(track, frame, u, v, target, side)
        self._active_arm = side
        before = self._pinch_pose(side)[0].copy()
        blocked, dry = self._e_hold or not self._click_to_steer, self._dry_run or not self._armed
        self.target_world_pos[side] = target.tolist()
        start = self.step_index
        goal = target + [0, 0, 0.11]
        if not blocked and not dry:
            op = self._op("move", side, goal.copy(), tol=0.0009)
            op.update(tracker=tracker, manual=not track)
            self._enqueue_ops([op])
        self.last_command = "click"
        after = self._pinch_pose(side)[0]
        robot, art = self._arm_pair(side)
        return ClickSteerResult(
            not blocked,
            camera,
            u,
            v,
            depth,
            target.tolist(),
            before.tolist(),
            after.tolist(),
            (goal - before).tolist(),
            (after - before).tolist(),
            self._numpy(art.data.joint_pos[0, robot.arm_joint_indices]).tolist(),
            float(np.linalg.norm(target + [0, 0, 0.11] - after)),
            self.step_index - start,
            dry,
            "Blocked" if blocked else "OK",
        )

    def _pick_ops(self, side, source, lift_z):
        return [
            self._op("grip", side, 1.0),
            self._op("move", side, source + [0, 0, 0.11]),
            self._op("move", side, source + [0, 0, 0.004]),
            self._op("grip", side, 0.0),
            self._op("move", side, np.array([source[0], source[1], lift_z]), tol=0.0009),
        ]

    def _place_ops(self, side, dest):
        place_z = max(dest[2] + 0.045, 0.825)
        lift_z = max(self._pinch_pose(side)[0][2], place_z + 0.09, 0.94)
        return [
            self._op("move", side, [dest[0], dest[1], lift_z]),
            self._op("move", side, [dest[0], dest[1], place_z], tol=0.0009, steps=84),
            self._op("settle", side, steps=8),
            self._op("grip", side, 1.0),
            self._op("move", side, [dest[0], dest[1], max(place_z + 0.18, 1.02)]),
            self._op("home", side),
            self._op("settle", side),
        ]

    def double_pick(self, camera, u, v, arm=None):
        if self._e_hold or not self._click_to_steer:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        source = self._grasp_target(self.get_frames()[camera], u, v)
        side = self._choose_arm(source, arm)
        self._active_arm = side
        self.target_world_pos[side] = source.tolist()
        self.last_command = "double_pick"
        self._enqueue_ops(self._pick_ops(side, source, source[2] + 0.14))
        return {"ok": True}

    def drag_pick_place(self, camera, u1, v1, u2, v2, arm=None):
        if self._e_hold or not self._click_to_steer:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        frame = self.get_frames()[camera]
        source = self._grasp_target(frame, u1, v1)
        dest, _ = camera_target(frame, u2, v2)
        side = self._choose_arm(source, arm)
        self._active_arm = side
        self.target_world_pos[side] = dest.tolist()
        self.last_command = "drag_pick_place"
        place_ops = self._place_ops(side, dest)
        ops = self._pick_ops(side, source, max(source[2] + 0.13, place_ops[0]["target"][2]))
        ops.extend(place_ops)
        self._enqueue_ops(ops)
        return {"ok": True}

    def _delta_move(self, dx_m, dy_m, dz_m, dyaw_deg, dpitch_deg, droll_deg, arm):
        side = self._arm(arm)
        op = self._op("jog", side, [dx_m, dy_m, dz_m], tol=0.00035, steps=48)
        op["angles"] = [droll_deg, dpitch_deg, dyaw_deg]
        if not self._e_hold and self._armed and not self._dry_run:
            self._enqueue_ops([op])
        return {"ok": not self._e_hold}

    def execute_macro(self, macro, arm=None):
        if self._e_hold:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        side = self._arm(arm)
        self.last_command = macro
        if macro == "reset":
            self.reset()
        elif macro in ("ready", "home", "retract"):
            self._enqueue_ops([self._op("home", side)])
        elif macro in ("close", "grasp", "open", "release"):
            opened = macro in ("open", "release")
            self._enqueue_ops([self._op("grip", side, float(opened))])
            self._grip_commands[side] = "open" if opened else "closed"
        elif macro == "grasp_lift":
            source = np.asarray(self.target_world_pos.get(side, self._pinch_pose(side)[0]))
            self._enqueue_ops(self._pick_ops(side, source, source[2] + 0.14))
        else:
            raise ValueError("Unknown macro: " + macro)
        return {"ok": True}

    def close(self):
        self._rt_ops.clear()
        self.env = self.obs_mgr = self._cached_obs = None
        self._obs_dirty = True
