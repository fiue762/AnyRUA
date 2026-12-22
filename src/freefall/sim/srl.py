"""Strict parser for centimetre-based Sim Robot Language commands."""

from dataclasses import dataclass
from typing import Union
import math


@dataclass
class SRLMotion:
    arm: str | None = None
    dx_cm: float = 0.0
    dy_cm: float = 0.0
    dz_cm: float = 0.0
    dyaw_deg: float = 0.0
    dpitch_deg: float = 0.0
    droll_deg: float = 0.0


@dataclass
class SRLMacro:
    arm: str | None
    name: str


@dataclass
class SRLClick:
    camera: str
    u: float
    v: float
    arm: str | None = None


@dataclass
class SRLSetting:
    key: str
    value: str


SRLCommand = Union[SRLMotion, SRLMacro, SRLClick, SRLSetting]


def has_arm_prefix(tokens: list[str]) -> bool:
    """A distance after 'left' or 'right' makes it a lateral move."""
    if tokens[0] in ("left", "right") and len(tokens) > 1:
        try:
            float(tokens[1])
        except ValueError:
            return True
        return False
    return tokens[0] in ("l", "r", "left", "right")


def parse_srl(text: str) -> list[SRLCommand]:
    """Parse a command sequence; reject incomplete or nonfinite operands."""
    commands: list[SRLCommand] = []
    directions = {
        "fwd": ("dx_cm", 1),
        "back": ("dx_cm", -1),
        "left": ("dy_cm", 1),
        "right": ("dy_cm", -1),
        "up": ("dz_cm", 1),
        "down": ("dz_cm", -1),
        "yaw": ("dyaw_deg", 1),
        "pitch": ("dpitch_deg", 1),
        "roll": ("droll_deg", 1),
    }
    settings = {
        "arm": {"left", "right", "dual"},
        "scale": {"micro", "fine", "med", "fast"},
        "steer": {"on", "off", "toggle"},
    }
    macros = {
        "grasp",
        "grasp_lift",
        "release",
        "open",
        "close",
        "ready",
        "retract",
        "home",
        "reset",
    }

    def number(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Operands must be finite")
        return value

    for part in text.split(";"):
        tokens = part.lower().split()
        if not tokens:
            continue
        arm = None
        if has_arm_prefix(tokens):
            arm = {"l": "left", "r": "right"}.get(tokens[0], tokens[0])
            tokens = tokens[1:]
        if not tokens:
            raise ValueError("Missing command after arm")
        key = tokens[0]
        if key in settings and arm is None and len(tokens) == 2 and tokens[1] in settings[key]:
            commands.append(SRLSetting(key, tokens[1]))
        elif key in macros and len(tokens) == 1:
            commands.append(SRLMacro(arm, key))
        elif key == "click" and len(tokens) == 4 and tokens[1] in ("head", "left_wrist", "right_wrist"):
            commands.append(SRLClick(tokens[1], number(tokens[2]), number(tokens[3]), arm))
        elif key in directions and len(tokens) % 2 == 0:
            motion = SRLMotion(arm)
            for direction, operand in zip(tokens[::2], tokens[1::2]):
                if direction not in directions:
                    raise ValueError(f"Unknown motion direction: {direction}")
                field, sign = directions[direction]
                setattr(motion, field, getattr(motion, field) + sign * number(operand))
            commands.append(motion)
        else:
            raise ValueError(f"Invalid SRL command: {part.strip()}")
    return commands
