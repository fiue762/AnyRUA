"""Immutable camera gestures and relative robot motions."""

from dataclasses import dataclass, asdict
import re
import math
from . import srl


@dataclass(frozen=True)
class SRLStep:
    kind: str
    arm: str = "right"
    camera: str = "head"
    u: float | None = None
    v: float | None = None
    u1: float | None = None
    v1: float | None = None
    u2: float | None = None
    v2: float | None = None
    macro: str | None = None
    dx_m: float = 0.0
    dy_m: float = 0.0
    dz_m: float = 0.0
    dyaw_deg: float = 0.0
    dpitch_deg: float = 0.0
    droll_deg: float = 0.0
    key: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class ActionPlan:
    steps: tuple[SRLStep, ...]


def parse_srl(script: str, default_arm: str = "right") -> ActionPlan:
    steps = []
    for part in re.split(r"[;\n]", script):
        tokens = part.lower().split()
        if not tokens:
            continue
        arm = default_arm
        if srl.has_arm_prefix(tokens):
            arm = {"l": "left", "r": "right"}.get(tokens[0], tokens[0])
            tokens.pop(0)
        if not tokens:
            raise ValueError("Missing command")
        key = tokens[0]
        body = " ".join(tokens[1:])
        coords = re.sub(r"[(),]|->", " ", body).split()
        camera = "head"
        if coords and coords[0] in ("head", "left_wrist", "right_wrist"):
            camera = coords.pop(0)
        if key in ("drag", "drag_z", "click", "double", "pick") and len(coords) == (
            4 if key in ("drag", "drag_z") else 2
        ):
            try:
                values = [float(x) for x in coords]
            except ValueError:
                values = []
            if values:
                if not all(math.isfinite(x) for x in values):
                    raise ValueError("Coordinates must be finite")
                fields = ("u1", "v1", "u2", "v2") if key in ("drag", "drag_z") else ("u", "v")
                steps.append(
                    SRLStep(
                        {"pick": "double_pick", "double": "double_pick"}.get(key, key),
                        arm,
                        camera,
                        **dict(zip(fields, values)),
                    )
                )
                continue
        if key in ("pick", "place", "place_bin", "drag", "drag_z", "stack", "move", "click", "double", "bin"):
            raise ValueError("Enter object names in SkyDive for visual selection, or use camera pixels in SRL")
        for cmd in srl.parse_srl(" ".join(tokens)):
            if isinstance(cmd, srl.SRLMotion):
                steps.append(
                    SRLStep(
                        "delta",
                        arm,
                        dx_m=cmd.dx_cm / 100,
                        dy_m=cmd.dy_cm / 100,
                        dz_m=cmd.dz_cm / 100,
                        dyaw_deg=cmd.dyaw_deg,
                        dpitch_deg=cmd.dpitch_deg,
                        droll_deg=cmd.droll_deg,
                    )
                )
            elif isinstance(cmd, srl.SRLMacro):
                steps.append(SRLStep("macro", arm, macro=cmd.name))
            elif isinstance(cmd, srl.SRLSetting):
                steps.append(SRLStep("setting", arm, key=cmd.key, value=cmd.value))
    return ActionPlan(tuple(steps))


def _head_dimensions(adapter):
    try:
        try:
            frames = adapter.get_frames(include_arrays=False)
        except TypeError:
            frames = adapter.get_frames()
        return frames["head"].rgb.shape[:2]
    except (AttributeError, KeyError, TypeError):
        return 270, 480


def record_visual_gesture(adapter, kind, u1, v1, u2=None, v2=None, label="", *, head_shape=None):
    h, w = head_shape if head_shape is not None else _head_dimensions(adapter)

    def clamp(value, size):
        return float(max(0, min(1, value / size)))

    seq = getattr(adapter, "_visual_gesture_seq", 0) + 1
    adapter._visual_gesture_seq = seq
    adapter._last_visual_gesture = dict(
        seq=seq,
        kind=kind,
        u1=clamp(u1, w),
        v1=clamp(v1, h),
        u2=clamp(u1 if u2 is None else u2, w),
        v2=clamp(v1 if v2 is None else v2, h),
        label=label,
    )


def execute_srl_plan(adapter, script: str) -> dict:
    plan = parse_srl(script, getattr(adapter, "_active_arm", "right"))
    executed = []

    def run(step):
        fields = asdict(step)
        if step.kind == "macro":
            return adapter.execute_macro(step.macro, step.arm)
        if step.kind == "delta":
            return adapter.delta_move(
                **{k: fields[k] for k in ("dx_m", "dy_m", "dz_m", "dyaw_deg", "dpitch_deg", "droll_deg", "arm")}
            )
        if step.kind == "setting":
            name = dict(arm="active_arm", scale="step_scale", steer="click_to_steer")[step.key]
            value = step.value
            if step.key == "steer":
                value = not getattr(adapter.get_robot_state(), name) if value == "toggle" else value == "on"
            getattr(adapter, "set_" + name)(value)
            return {"ok": True}

        if step.kind in ("drag", "drag_z"):
            if step.camera == "head":
                record_visual_gesture(
                    adapter,
                    "drag",
                    step.u1,
                    step.v1,
                    step.u2,
                    step.v2,
                    label="SRL · drag Z" if step.kind == "drag_z" else "SRL · drag XY",
                )
            return adapter.drag_move(
                step.camera,
                step.u1,
                step.v1,
                step.u2,
                step.v2,
                arm=step.arm,
                axis="z" if step.kind == "drag_z" else "xy",
            )
        if step.camera == "head":
            record_visual_gesture(
                adapter, "pick" if step.kind == "double_pick" else "click", step.u, step.v, label=f"SRL · {step.kind}"
            )
        return getattr(adapter, "double_pick" if step.kind == "double_pick" else "click_steer")(
            step.camera, step.u, step.v, arm=step.arm
        )

    for step in plan.steps:
        # Resolve each gesture against the camera after the previous motion finishes.
        if getattr(adapter, "_realtime_stream", False):

            def thunk(step=step):
                return run(step)

            if hasattr(adapter, "_rt_ops"):
                adapter._rt_ops.append({"kind": "resolve", "fn": thunk})
            elif hasattr(adapter, "_rt_fns"):
                adapter._rt_fns.append(thunk)
            elif hasattr(adapter, "_srl_queue"):
                adapter._srl_queue.append(thunk)
                adapter.step_rtc_tick()
            else:
                executed.append(run(step))
                continue
            result = {"ok": True, "queued": True}
        else:
            result = run(step)
            while adapter.step_rtc_tick():
                pass
        executed.append(result.to_dict() if hasattr(result, "to_dict") else result)
    return dict(ok=True, steps=len(plan.steps), srl=script, executed=executed)
