"""Only X11 events. No action expansion, implicit retry, parameter completion or semantic correction."""

import math
import re
import time

from freefall.sim.dsl import parse_srl

BUTTONS = (
    "grasp",
    "release",
    "ready",
    "retract",
    "yaw_plus",
    "yaw_minus",
    "pitch_plus",
    "pitch_minus",
    "roll_plus",
    "roll_minus",
)


def locate(box, where, points):
    x, y, w, h = box
    if where in points:
        u, v = points[where][:2]
    elif re.fullmatch(r"[0-9]{1,3} [0-9]{1,3}", where):
        u, v = map(int, where.split())
    else:
        return
    if not (0 <= u < 1000 and 0 <= v < 1000):
        return
    return (
        min(math.ceil(x + w) - 1, max(math.ceil(x), round(x + u * w / 1000))),
        min(math.ceil(y + h) - 1, max(math.ceil(y), round(y + v * h / 1000))),
    )


def vertical(box, amount):
    x, y, w, h = box
    if not 0.2 <= abs(amount) <= 15:
        return
    delta = round(amount * h / 30)
    cx, cy = round(x + w / 2), round(y + h / 2)
    if abs(delta) < 2:
        return
    return (cx, cy + delta // 2), (cx, cy + delta // 2 - delta)


def execute(gui, line, data, previous):
    box = gui.layout["head"]
    x, y, w, h = box
    if line in BUTTONS:
        if line not in gui.layout and line not in ("grasp", "release", "ready"):
            return "button unavailable"
        gui.control(line)
    elif line in ("arm left", "arm right") and line[4:] in data["arms"]:
        gui.control(line[4:])
    elif m := re.fullmatch(r"(hover|drag) (.+)", line):
        point = locate(box, m[2], data["points"])
        if not point:
            return "position syntax or range (use non-negative X Y in 0..999)"
        if m[1] == "hover":
            gui.key("Shift_L", True)
            try:
                gui.click(*point)
            finally:
                gui.key("Shift_L", False)
        else:
            start = previous or (round(x + w / 2), round(y + h / 2))
            if math.dist(start, point) < 24:
                # XY is absolute. Source is only the mouse-down anchor.
                start = (round(x + w * (0.25 if point[0] > x + w / 2 else 0.75)), round(y + h / 2))
            gui.drag(start, point)
        return point
    elif m := re.fullmatch(r"wrist_click (?:(left|right) )?([0-9]{1,3} [0-9]{1,3})", line):
        side = m[1] or data.get("active", "right")
        if side not in data["arms"]:
            return "arm unavailable"
        wbox = gui.layout.get(f"{side}_wrist")
        if not wbox:
            return "wrist camera unavailable"
        point = locate(wbox, m[2], {})
        if not point:
            return "wrist position range"
        gui.click(*point)
    elif m := re.fullmatch(r"drag_z ([+-]?(?:\d+(?:\.\d+)?|\.\d+))", line):
        path = vertical(box, float(m[1]))
        if not path:
            return "drag_z max 15 (use SRL down/up)"
        gui.drag(*path, True)
    elif re.fullmatch(
        r"(?:SRL )?(?:l|r|left|right)(?: (?:fwd|back|left|right|up|down|yaw|pitch|roll) [+-]?(?:\d+(?:\.\d+)?|\.\d+)){1,6}",
        line,
    ):
        line = line.removeprefix("SRL ")
        if {"l": "left", "r": "right"}[line[0]] not in data["arms"]:
            return "arm unavailable"
        if len(line) > 120 or any(abs(float(v)) > 90 for v in line.split()[2::2]):
            return "SRL range"
        try:
            plan = parse_srl(line)
        except ValueError:
            return "SRL syntax"
        if len(plan.steps) != 1 or plan.steps[0].kind != "delta":
            return "SRL single motion"
        gui.control("srl-input")
        gui.key("Control_L", True)
        gui.tap("a")
        gui.key("Control_L", False)
        for c in line:
            gui.tap({" ": "space", ".": "period", "-": "minus", "+": "plus"}.get(c, c))
            time.sleep(0.025)
        time.sleep(0.15)
        if gui.text("srl-input") != line:
            raise RuntimeError("keyboard mismatch")
        gui.event("typed", line)
        gui.control("execute")
    else:
        return "one action syntax"
