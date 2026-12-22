"""Reject ambiguous gestures before any part of a movement is dispatched."""

import math
from dataclasses import asdict

from .dsl import parse_srl


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_arm(body):
    if body.get("arm") not in (None, "left", "right"):
        raise ValueError("Choose a single arm or omit arm")


def validate_screen_action(kind, body, camera_shapes):
    camera = body.get("camera")
    if camera not in ("head", "left_wrist", "right_wrist") or camera not in camera_shapes:
        raise ValueError("Choose an available camera")
    height, width = camera_shapes[camera]
    _check_arm(body)
    for flag in ("direct", "track"):
        if flag in body and type(body[flag]) is not bool:
            raise ValueError("Gesture options must be booleans")
    if body.get("track") and (kind != "click_steer" or camera != "head"):
        raise ValueError("Tracking requires a head camera click")
    if "axis" in body and (kind != "drag_move" or body["axis"] not in ("xy", "z")):
        raise ValueError("Expected xy or z for drag_move")
    pairs = (("u1", "v1"), ("u2", "v2")) if kind in ("drag_move", "drag_pick_place") else (("u", "v"),)
    for x, y in pairs:
        u, v = body.get(x), body.get(y)
        if not (_number(u) and _number(v) and 0 <= u < width and 0 <= v < height):
            raise ValueError("Use finite pixel coordinates inside the calibrated camera image")
    if body.get("axis") == "z" and abs(body["v2"] - body["v1"]) > height / 2:
        raise ValueError("Height drag exceeds half the image height")


def validate_pad(body):
    _check_arm(body)
    if body.get("pad") not in ("reach_lateral", "elevation_yaw"):
        raise ValueError("Unknown pad")
    for key in ("x_norm", "y_norm"):
        value = body.get(key)
        if not (_number(value) and -1 <= value <= 1):
            raise ValueError("Pad coordinates must be between -1 and 1")


def validate_robot_srl(command, camera_shapes):
    """Check the entire batch, including late gestures, before queuing step one."""
    if not isinstance(command, str):
        raise ValueError("Expected a command string")
    steps = parse_srl(command).steps
    if not steps:
        raise ValueError("Empty command")
    shapes = None
    for step in steps:
        if step.macro == "reset" or step.key == "steer":
            raise ValueError("This control requires an operator")
        if step.kind in ("click", "double_pick", "drag", "drag_z"):
            if shapes is None:
                shapes = camera_shapes()
            kind = {"drag": "drag_move", "drag_z": "drag_move", "click": "click_steer"}.get(step.kind, step.kind)
            validate_screen_action(kind, asdict(step) | ({"axis": "z"} if step.kind == "drag_z" else {}), shapes)
    return steps
