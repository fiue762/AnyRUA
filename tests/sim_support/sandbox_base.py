"""Deterministic articulated 3D sandbox implementation."""

from __future__ import annotations
import numpy as np
from freefall.sim.adapters.base import SimEnvAdapter
from freefall.sim.rtc import RTCScheduler, ActionWaypoint, build_cartesian_arc_waypoints
from freefall.sim.types import ArmState, SimState, ClickSteerResult
from freefall.sim.ik import make_dual_arm_chain, make_franka_panda_chain, solve_dls_ik, rotation_matrix_to_quat_wxyz
from freefall.sim.camera_math import (
    sample_robust_depth,
    unproject_pixel_to_world,
    project_world_to_pixel,
    compute_displacement_and_clamp,
)
from .sandbox_renderer import SceneSpec, SimObject, make_lookat_calibration, render_camera_view


class SandboxSimAdapter(SimEnvAdapter):
    def __init__(self, benchmark="robodojo", task_name=None, **kwargs):
        self.benchmark = benchmark
        self.task_name = (
            task_name
            or {"libero": "libero_spatial:0", "robotwin": "dual_bottle_pick", "robodojo": "shelf_coconut_water"}[
                benchmark
            ]
        )
        self._active_arm = "right"
        self._step_scale = "med"
        self._step_scale_cm = 6.0
        self._armed = self._click_to_steer = True
        self._dry_run = self._e_hold = self._show_segmentation = False
        self.rtc = RTCScheduler()
        self._streaming_rtc = False
        self.reset()

    def reset(self, seed=None, task_name=None):
        self.rtc.clear()
        if task_name:
            self.task_name = task_name
        self.rng = np.random.default_rng(seed)
        self.chains = (
            {"right": make_franka_panda_chain(base_pos=np.array([-0.15, 0, 0.91]))}
            if self.benchmark == "libero"
            else {a: make_dual_arm_chain(a) for a in ("left", "right")}
        )
        self.q = {a: np.array([j.rest for j in c.joints]) for a, c in self.chains.items()}
        self.gripper_open = {a: 1.0 for a in self.chains}
        self.grasped_object_id = {a: None for a in self.chains}
        self.scene = SceneSpec(
            (215, 222, 232),
            [],
            [],
            {
                "name": "order_bin",
                "pos": (0.35, -0.24, 1.05 if self.benchmark == "robodojo" else 0.90),
                "size": (0.16, 0.16, 0.02),
                "color_rgb": (45, 70, 105),
            },
        )

        def obj(name, pos, color, cap=None, shape="bottle", size=(0.058, 0.058, 0.145)):
            self.scene.objects.append(SimObject(name, name, name, pos, size, color, cap, shape))

        if self.benchmark == "robodojo":
            self.scene.surfaces = [dict(pos=(0.57, 0, 1.12), size=(0.02, 0.72, 0.64), color_rgb=(228, 233, 240))]
            for z in (0.92, 1.14):
                self.scene.surfaces.extend(
                    [
                        dict(pos=(0.47, 0, z - 0.012), size=(0.22, 0.68, 0.024), color_rgb=(245, 248, 250)),
                        dict(pos=(0.36, 0, z - 0.012), size=(0.012, 0.68, 0.025), color_rgb=(180, 190, 200)),
                    ]
                )
            specs = [
                ("coconut_water", -0.09, 1.14, (245, 248, 245), (35, 195, 65)),
                ("cola", 0.09, 1.14, (145, 25, 30), (220, 35, 35)),
                ("lemon_tea", 0.25, 1.14, (242, 212, 65), (245, 245, 240)),
                ("milk_drink", -0.25, 1.14, (195, 225, 248), (35, 115, 235)),
                ("strawberry_milk", 0.20, 0.92, (245, 145, 175), (225, 70, 125)),
                ("orange_juice", 0, 0.92, (245, 145, 35), (235, 110, 20)),
                ("green_tea", -0.20, 0.92, (130, 215, 155), (30, 130, 65)),
            ]
            for name, y, z, color, cap in specs:
                obj(name, (0.46, y, z + 0.0725), color, cap)
        else:
            self.scene.surfaces = [
                dict(
                    pos=(0.48, 0, 0.88),
                    size=(0.65, 0.85, 0.04),
                    color_rgb=(175, 125, 80) if self.benchmark == "libero" else (235, 240, 245),
                )
            ]
            if self.benchmark == "libero":
                obj("akita_black_bowl_1", (0.43, -0.12, 0.93), (35, 35, 40), shape="bowl", size=(0.10, 0.10, 0.06))
                obj("plate_1", (0.40, 0.16, 0.91), (245, 245, 240), shape="plate", size=(0.16, 0.16, 0.02))
                obj(
                    "glazed_rim_porcelain_ramekin_1",
                    (0.57, 0.02, 0.93),
                    (220, 225, 230),
                    shape="bowl",
                    size=(0.07, 0.07, 0.06),
                )
                obj("cookies_1", (0.56, -0.22, 0.94), (195, 150, 95), shape="cube", size=(0.09, 0.06, 0.08))
                self.scene.target_zone = dict(
                    pos=(0.40, 0.16, 0.91), size=(0.16, 0.16, 0.002), color_rgb=(245, 245, 240)
                )
            else:
                obj("bottle_left", (0.46, 0.18, 0.9725), (70, 210, 120), (25, 150, 60))
                obj("bottle_right", (0.46, -0.18, 0.9725), (70, 150, 235), (35, 90, 230))
                obj("cube_red", (0.38, 0.06, 0.935), (240, 50, 45), shape="cube", size=(0.07, 0.07, 0.07))
                obj("cube_yellow", (0.55, -0.02, 0.935), (245, 220, 35), shape="cube", size=(0.07, 0.07, 0.07))
        for arm, chain in self.chains.items():
            self.q[arm] = solve_dls_ik(
                chain, self.q[arm], np.array([0.25, 0.28 if arm == "left" else -0.28, 1.02])
            ).joint_target
        self.target_world_pos = {}
        self.target_uv_proj = {}
        self.step_index = 0
        self.success = False
        self.last_command = "reset"
        self.last_delta_cm = None
        return self.get_state()

    def _pose(self, a):
        return self.chains[a].forward_kinematics(self.q[a])

    def _arm(self, a):
        a = a or self._active_arm
        if a == "dual":
            return "right"
        if a not in self.chains:
            if len(self.chains) == 1:
                return "right"
            raise ValueError("Unknown arm")
        return a

    def get_state(self):
        arms = {}
        for a, c in self.chains.items():
            p, r, links = self._pose(a)
            obj = next((o for o in self.scene.objects if o.object_id == self.grasped_object_id[a]), None)
            d = min(
                (np.linalg.norm(p - o.pos) for o in self.scene.objects if o.grasped_by is None),
                default=0.0 if obj else 1.0,
            )
            arms[a] = ArmState(
                a,
                self.q[a].tolist(),
                [j.name for j in c.joints],
                tuple(p),
                rotation_matrix_to_quat_wxyz(r),
                self.gripper_open[a],
                obj is not None,
                obj.name if obj else None,
                float(d / 3 if d < 0.11 else d),
                d < 0.11,
                c.joint_margin_mm(self.q[a]),
                np.asarray(links).tolist(),
            )
            nearest = min(
                (o for o in self.scene.objects if o.grasped_by is None),
                key=lambda o: np.linalg.norm(p - o.pos),
                default=None,
            )
            arms[a].aligned_object = (
                nearest.name if nearest is not None and np.linalg.norm(p - nearest.pos) < 0.13 else None
            )
        return SimState(
            self.benchmark,
            "sandbox",
            "3D IK sandbox",
            self.task_name,
            self.task_name,
            self.step_index,
            arms,
            self._active_arm,
            self._step_scale,
            self._step_scale_cm,
            self._armed,
            self._dry_run,
            self._e_hold,
            self._click_to_steer,
            self._show_segmentation,
            self.success,
            self.last_command,
            self.last_delta_cm,
            self.target_world_pos,
            self.target_uv_proj,
            [o.to_dict() for o in self.scene.objects],
            30.0,
            list(arms) + (["dual"] if len(arms) > 1 else []),
            [self.task_name],
        )

    def get_frames(self, include_arrays: bool = True):
        eye, target = (
            ((-0.18, 0, 1.24), (0.46, 0, 1.14))
            if self.benchmark == "robodojo"
            else ((-0.20, -0.40, 1.55), (0.46, 0, 0.94))
        )
        cams = {"head": make_lookat_calibration("head", 480, 270, eye, target, fov_deg=54.0)}
        for name, a in [("left_wrist", "left"), ("right_wrist", "right")]:
            p, r, _ = self._pose(self._arm(a))
            cams[name] = make_lookat_calibration(name, 320, 180, p + [0.06, 0, 0.055], p + [0.36, 0, 0.015])
        frames = {
            n: render_camera_view(c, self.scene, self.get_state().arms, self._show_segmentation)
            for n, c in cams.items()
        }
        if not include_arrays:
            for frame in frames.values():
                frame.depth = frame.segmentation = None
        return frames

    def set_e_hold(self, hold):
        super().set_e_hold(hold)
        if hold:
            self.rtc.clear()

    def rtc_status(self):
        return self.rtc.status()

    def step_rtc_tick(self):
        if self._e_hold:
            self.rtc.clear()
            return False
        wp = self.rtc.pop_next()
        if wp is None:
            return False
        a = self._rtc_arm
        before = self._pose(a)[0]
        self.q[a] = wp.q.copy()
        for o in self.scene.objects:
            if o.object_id == self.grasped_object_id[a]:
                o.pos = tuple(np.asarray(o.pos) + self._pose(a)[0] - before)
        if wp.gripper_open is not None:
            self.gripper_open[a] = wp.gripper_open
        if wp.macro_hook:
            self.execute_macro({"attach": "grasp", "detach": "release", "check_success": "release"}[wp.macro_hook], a)
        self.step_index += 1
        return True

    def _submit(self, a, waypoints):
        if self.rtc.has_pending() and self._rtc_arm != a:
            while self.step_rtc_tick():
                pass
        self._rtc_arm = a
        result = self.rtc.submit_chunk(waypoints)
        if not self._streaming_rtc:
            while self.rtc.has_pending():
                self.step_rtc_tick()
        return result

    def _move(self, a, ik):
        target = self.chains[a].forward_kinematics(ik.joint_target)[0]
        self._submit(a, build_cartesian_arc_waypoints(self.chains[a], self.q[a], target))

    def _pixel_target(self, camera, u, v, a):
        f = self.get_frames()[camera]
        depth = np.where(f.segmentation != -1, f.depth, np.nan) if f.segmentation is not None else f.depth
        d = sample_robust_depth(depth, u, v, radius=3)
        return unproject_pixel_to_world(u, v, d, f.calibration, fallback_ref_point=self._pose(a)[0])[0]

    def double_pick(self, camera, u, v, arm=None):
        return self._gesture(camera, u, v, None, None, arm)

    def drag_pick_place(self, camera, u1, v1, u2, v2, arm=None):
        return self._gesture(camera, u1, v1, u2, v2, arm)

    def _gesture(self, camera, u, v, u2, v2, arm):
        a = self._arm(arm)
        if self._e_hold or not self._click_to_steer:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        p = self._pixel_target(camera, u, v, a)
        q = self.q[a]
        path = []

        def arc(target, n, grip, clearance=0.06):
            nonlocal q
            points = build_cartesian_arc_waypoints(self.chains[a], q, target, grip, clearance, n)
            path.extend(points)
            q = points[-1].q

        arc(p, 12, 1.0)
        path.extend(ActionWaypoint(q.copy(), gripper_open=float(g)) for g in np.linspace(1, 0.22, 4))
        path[-1].macro_hook = "attach"
        arc(p + [0, 0, 0.10], 6, 0.22)
        if u2 is not None:
            dest = self._pixel_target(camera, u2, v2, a)
            zone = np.asarray(self.scene.target_zone["pos"])
            uv = project_world_to_pixel(zone, self.get_frames()[camera].calibration)
            if np.linalg.norm((dest - zone)[:2]) <= 0.16 or (
                uv is not None and np.linalg.norm(np.array([u2, v2]) - np.asarray(uv[:2])) < 28
            ):
                dest = zone
            arc(dest + [0, 0, 0.08], 12, 0.22)
            arc(dest + [0, 0, 0.02], 6, 0.22, 0)
            path.extend(ActionWaypoint(q.copy(), gripper_open=float(g)) for g in np.linspace(0.22, 1, 4))
            path[-1].macro_hook = "detach"
            arc(dest + [0, 0, 0.09], 5, 1.0, 0)
        return {"ok": True, "rtc": self._submit(a, path)}

    def click_steer(self, camera, u, v, arm=None, direct=True, enqueue_rtc=False):
        a = self._arm(arm)
        frames = self.get_frames()
        if camera not in frames:
            raise ValueError("Unknown camera")
        p = self._pose(a)[0]
        f = frames[camera]
        d = None
        if f.segmentation is not None:
            # Invalid/background depths are rejected by the regular sampler.
            non_robot_depth = np.where(f.segmentation != -1, f.depth, np.nan)
            d = sample_robust_depth(non_robot_depth, u, v, radius=3)
        if d is None:
            d = sample_robust_depth(f.depth, u, v, radius=3)
        target, _ = unproject_pixel_to_world(u, v, d, f.calibration, fallback_ref_point=p)
        carrying = self.grasped_object_id[a] is not None
        zone = np.asarray(self.scene.target_zone["pos"])
        if carrying and np.linalg.norm((target - zone)[:2]) <= 0.16:
            target = zone.copy()
        self.target_world_pos[a] = target.tolist()
        self.target_uv_proj[a] = {
            n: list(project_world_to_pixel(target, f.calibration) or []) for n, f in frames.items()
        }
        raw, delta = compute_displacement_and_clamp(p, target, self._step_scale_cm, direct=direct)
        if carrying:
            delta = target - p
        ik = solve_dls_ik(self.chains[a], self.q[a], p + delta)
        blocked = self._e_hold or not self._click_to_steer
        dry = self._dry_run or not self._armed
        if not blocked and not dry:
            self._move(a, ik)
        after = self._pose(a)[0]
        self.last_delta_cm = tuple((after - p) * 100)
        self.last_command = (
            "place_bin"
            if carrying and not blocked and not dry and np.linalg.norm((after - zone)[:2]) < 0.09
            else "click"
        )
        return ClickSteerResult(
            not blocked,
            camera,
            u,
            v,
            d,
            target.tolist(),
            p.tolist(),
            after.tolist(),
            raw.tolist(),
            (after - p).tolist(),
            ik.joint_target.tolist(),
            ik.residual_m,
            6 if not blocked and not dry else 0,
            dry,
            "E-HOLD active" if self._e_hold else "Click-to-steer is disabled" if not self._click_to_steer else "OK",
        )

    def delta_move(self, dx_m=0.0, dy_m=0.0, dz_m=0.0, dyaw_deg=0.0, dpitch_deg=0.0, droll_deg=0.0, arm=None):
        a = self._arm(arm)
        if self._e_hold:
            return {"ok": False, "message": "E-HOLD active"}
        p, r, _ = self._pose(a)
        ik = solve_dls_ik(self.chains[a], self.q[a], p + np.array([dx_m, dy_m, dz_m]))
        if not self._dry_run and self._armed:
            self._move(a, ik)
        return {"ok": True, "dry_run": self._dry_run or not self._armed}

    def execute_macro(self, macro, arm=None):
        a = self._arm(arm)
        if self._e_hold:
            return {"ok": False, "message": "E-HOLD active"}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        if macro == "reset":
            self.reset()
            return {"ok": True}
        if macro in ("grasp", "grasp_lift", "close", "toggle_grip"):
            if macro == "toggle_grip" and self.gripper_open[a] < 0.5:
                return self.execute_macro("open", a)
            self.gripper_open[a] = 0.22
            for o in self.scene.objects:
                if o.grasped_by is None and np.linalg.norm(np.asarray(o.pos) - self._pose(a)[0]) < 0.13:
                    self.grasped_object_id[a] = o.object_id
                    o.grasped_by = a
                    break
            if macro == "grasp_lift":
                self.delta_move(dz_m=0.10, arm=a)
        elif macro in ("release", "open"):
            self.gripper_open[a] = 1.0
            for o in self.scene.objects:
                if o.grasped_by == a:
                    o.grasped_by = None
            self.grasped_object_id[a] = None
            self.success = any(
                np.linalg.norm(np.asarray(o.pos) - self.scene.target_zone["pos"]) < 0.10 for o in self.scene.objects
            )
        elif macro in ("place", "place_bin", "bin"):
            delta = np.asarray(self.scene.target_zone["pos"]) - self._pose(a)[0]
            self.delta_move(*delta, arm=a)
            macro = "place_bin"
        elif macro == "lift":
            self.delta_move(dz_m=0.1, arm=a)
        elif macro in ("home", "ready", "retract"):
            q = np.array([j.rest for j in self.chains[a].joints])
            self.delta_move(*(self.chains[a].forward_kinematics(q)[0] - self._pose(a)[0]), arm=a)
        elif macro in ("disturb", "randomize"):
            for o in self.scene.objects:
                if o.grasped_by is None:
                    o.pos = tuple(np.asarray(o.pos) + self.rng.uniform(-0.04, 0.04, 3) * [1, 1, 0])
        elif macro == "scan":
            return {"ok": True, "objects": [o.name for o in self.scene.objects]}
        else:
            raise ValueError("Unknown macro: " + macro)
        self.last_command = macro
        return {"ok": True}
