"""Shared deterministic cockpit geometry and Pillow renderer."""

from dataclasses import dataclass, field, asdict
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def contains(self, x, y):
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    def center(self):
        return (self.x + self.w / 2, self.y + self.h / 2)


def buttons():
    result = {}
    for ids, y, x, w in [
        (["dry_run", "arm_toggle", "e_hold"], 16, 960, 96),
        (["reset", "click_steer"], 60, 314, 94),
        (["arm_left", "arm_right", "arm_dual"], 105, 804, 74),
        (["scale_micro", "scale_fine", "scale_med", "scale_fast"], 105, 1038, 54),
        (["toggle_grip", "grasp", "release"], 350, 804, 150),
        (["ready", "retract", "up", "down"], 390, 804, 112),
        (["yaw_minus", "yaw_plus", "pitch_minus", "pitch_plus", "roll_minus", "roll_plus"], 430, 804, 73),
    ]:
        for i, key in enumerate(ids):
            result[key] = Rect(x + i * (w + 4), y, w, 28)
    return result


@dataclass
class CockpitLayout:
    head_cam: Rect = Rect(16, 86, 768, 384)
    left_wrist: Rect = Rect(16, 496, 376, 166)
    right_wrist: Rect = Rect(408, 496, 376, 166)
    pad_reach: Rect = Rect(838, 164, 160, 160)
    pad_elev: Rect = Rect(1072, 164, 160, 160)
    buttons: dict = field(default_factory=buttons)

    def to_dict(self):
        return asdict(self)


def resolve_cockpit_click(layout, x, y, frames=None, *, shapes=None):
    for name, rect in [
        ("head", layout.head_cam),
        ("left_wrist", layout.left_wrist),
        ("right_wrist", layout.right_wrist),
    ]:
        if rect.contains(x, y):
            h, w = shapes[name] if shapes is not None else frames[name].rgb.shape[:2]
            return dict(kind="camera_click", camera=name, u=(x - rect.x) * w / rect.w, v=(y - rect.y) * h / rect.h)
    for name, rect in [("reach_lateral", layout.pad_reach), ("elevation_yaw", layout.pad_elev)]:
        cx, cy = rect.center()
        nx = (x - cx) / (rect.w / 2)
        ny = (cy - y) / (rect.h / 2)
        if nx * nx + ny * ny <= 1:
            return dict(kind="polar_pad", pad=name, x_norm=nx, y_norm=ny)
    for key, rect in layout.buttons.items():
        if rect.contains(x, y):
            return dict(kind="button", id=key)
    return dict(kind="none")


def render_cockpit_composite(
    state, frames, layout=None, cursor_xy=None, last_click_xy=None, *, show_task=True, robot_view=False
):
    l = layout or CockpitLayout()
    im = Image.new("RGB", (1280, 720), "#090f1a")
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=12)

    def text(x, y, s, c="#d7e5f5"):
        d.text((x, y), str(s), fill=c, font=font)

    def pill(x, y, s):
        bounds = d.textbbox((x, y), str(s), font=font)
        overlay = ImageDraw.Draw(im, "RGBA")
        overlay.rounded_rectangle(
            (bounds[0] - 4, bounds[1] - 3, bounds[2] + 4, bounds[3] + 3), 3, fill=(8, 18, 30, 220)
        )
        text(x, y, s)

    def box(r):
        d.rounded_rectangle((r.x, r.y, r.x + r.w - 1, r.y + r.h - 1), 4, fill="#101829", outline="#1f2d45")

    text(18, 18, "✕ AnyRUA SKYDIVE COCKPIT", "#38bdf8")
    if not robot_view:
        text(320, 18, state.engine_label)
    if show_task:
        text(18, 40, state.task_description)
    for name, r in [("head", l.head_cam), ("left_wrist", l.left_wrist), ("right_wrist", l.right_wrist)]:
        box(Rect(r.x, r.y - 22, r.w, r.h + 22))
        text(r.x + 8, r.y - 18, name.upper().replace("_", " "))
        im.paste(Image.fromarray(frames[name].rgb).resize((r.w, r.h)), (r.x, r.y))
        if name != "head":
            a = state.arms.get(name.split("_")[0], state.arms["right"])
            c = "#38bdf8" if name == "left_wrist" else "#f59e0b"
            cx, cy = r.center()
            for rad in (28, 40):
                d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=c, width=2)
            d.line((cx - 52, cy, cx + 52, cy), fill=c)
            d.line((cx, cy - 52, cx, cy + 52), fill=c)
            text(r.x + 190, r.y - 18, f"Open {a.gripper_open:.0%}", c)
    if not robot_view:
        delta_label = "MONITOR"
        if state.last_delta_cm is not None:
            dx, dy, dz = (float(v) for v in state.last_delta_cm)
            delta_label = f"{state.active_arm} / {dx:+.1f} {dy:+.1f} {dz:+.1f} cm"
        pill(24, 92, delta_label)
        pill(24, 450, "E-HOLD" if state.e_hold else "ARMED" if state.armed else "DISARMED")
        a = state.arms.get(state.active_arm, state.arms["right"])
        pill(510, 450, state.active_arm.upper() + " / " + " ".join(f"{v * 1000:.0f}" for v in a.eef_pos) + " mm")
    text(804, 86, "ACTIVE ARM")
    text(1038, 86, f"STEP SCALE   {state.step_scale_cm * 10:g} mm")
    for title, r in [("REACH & LATERAL", l.pad_reach), ("ELEVATION & YAW", l.pad_elev)]:
        cx, cy = r.center()
        text(r.x, 142, title)
        for rad in (12, 34, 80):
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline="#f59e0b")
        d.line((cx - 80, cy, cx + 80, cy), fill="#526078")
        d.line((cx, cy - 80, cx, cy + 80), fill="#526078")
        text(cx + 4, cy - 76, f"{state.step_scale_cm * 10:g} mm")
    for key, r in l.buttons.items():
        if robot_view and key in {"arm_toggle", "dry_run", "reset", "click_steer"}:
            continue
        box(r)
        label = key.replace("_", " ").upper()
        if key.startswith("scale_"):
            label = dict(micro="2 mm", fine="2 cm", med="6 cm", fast="14 cm")[key[6:]]
        if key.endswith(("_plus", "_minus")):
            label = label.replace(" PLUS", " +").replace(" MINUS", " −")
        text(
            r.x + 6,
            r.y + 7,
            label,
            "#ef4444" if key == "e_hold" else "#d7e5f5",
        )
    twin_rect = Rect(804, 480, 460, 182)
    box(twin_rect)
    if robot_view:
        # Agent screenshots never expose the simulator skeleton, inferred
        # clearance, or any interpolated UI coordinates.
        text(814, 488, "ROBOT FEEDBACK   /   TCP IN MM")
        for i, name in enumerate(("left", "right")):
            arm = state.arms.get(name)
            if arm is not None:
                xyz = "  ".join(f"{v * 1000:.1f}" for v in arm.eef_pos)
                text(814, 524 + i * 46, f"{name.upper()}     {xyz}     OPEN {arm.gripper_open:.0%}")
    else:
        _draw_operator_twin(d, text, state, twin_rect)
    text(18, 686, "Drag XY    Shift + drag Z    Triple-click grip    G close    V open")
    if not robot_view:
        for pt, rad, c in [(last_click_xy, 16, "#10b981"), (cursor_xy, 5, "#38bdf8")]:
            if pt:
                x, y = pt
                d.ellipse((x - rad, y - rad, x + rad, y + rad), outline=c, width=2)
    out = BytesIO()
    im.save(out, format="JPEG", quality=86)
    return out.getvalue()


def _draw_operator_twin(d, text, state, twin_rect):
    text(814, 488, "KINEMATIC TWIN")
    for i in range(9):
        d.line((820 + i * 48, 650, 1010 + i * 20, 530), fill="#1f2d45")
        d.line((820, 550 + i * 13, 1250, 550 + i * 13), fill="#1f2d45")
    projected = {
        name: [(p[1] * 170, -p[2] * 145 + p[0] * 25) for p in a.link_positions] for name, a in state.arms.items()
    }
    all_pts = [p for pts in projected.values() for p in pts]
    xmin, xmax = twin_rect.x + 10, twin_rect.x + twin_rect.w - 10
    ymin, ymax = twin_rect.y + 18 + 4, twin_rect.y + twin_rect.h - 10 - 4
    if all_pts:
        lo_x, hi_x = min(p[0] for p in all_pts), max(p[0] for p in all_pts)
        lo_y, hi_y = min(p[1] for p in all_pts), max(p[1] for p in all_pts)
        scale = min(1.0, (xmax - xmin) / max(hi_x - lo_x, 1e-9), (ymax - ymin) / max(hi_y - lo_y, 1e-9))
        cx, cy = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2
    for name, a in state.arms.items():
        pts = [
            (
                max(xmin, min(xmax, (xmin + xmax) / 2 + (x - cx) * scale)),
                max(ymin, min(ymax, (ymin + ymax) / 2 + (y - cy) * scale)),
            )
            for x, y in projected[name]
        ]
        c = "#38bdf8" if name == "left" else "#f59e0b"
        if len(pts) > 1:
            d.line(pts, fill=c, width=3)
        for x, y in pts:
            d.ellipse((x - 3, y - 3, x + 3, y + 3), outline=c)
        text(1110, 510 + (18 if name == "right" else 0), f"{name} {a.margin_mm:.0f} mm", c)
