"""Short-lived measurements for one camera-control session. No task logic."""

import math
import re

from .dsl import parse_srl


def _translation(line):
    if not re.match(r"^(?:l|r|left|right) ", line):
        return None
    try:
        plan = parse_srl(line)
    except ValueError:
        return None
    if len(plan.steps) != 1:
        return None
    step = plan.steps[0]
    if step.kind != "delta" or step.dyaw_deg or step.dpitch_deg or step.droll_deg:
        return None
    vector = (step.dx_m * 1000, step.dy_m * 1000, step.dz_m * 1000)
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        return None
    return step.arm, vector, length


class TurnFeedback:
    """Attach the last measured hover reference and guard against stalled requests."""

    def __init__(self):
        self._hover = None
        self._pending = None
        self._stalled = None
        self._rejected = None
        self._blocked = {}

    def observe(self, packet):
        """Use only the robot readings already visible to the model."""
        last = self._pending
        self._pending = None
        active = packet["active_arm"]
        arms = packet["arms"]
        if self._rejected:
            packet["input_error"] = self._rejected
            self._rejected = None
        if last:
            receipt = packet.get("motion") or {}
            failed = receipt.get("status") in {"failed", "rejected"}
            if last.startswith(("click ", "track ", "press h")) or failed:
                self._hover = None
            delta = packet.get("measured_delta_mm", {})
            moved = any(any(xyz) for xyz in delta.values())
            # Keep a blocked direction across finger changes, waits and motions
            # of the other arm. Reassess after an actual change of position.
            if not failed and last not in ("press g", "press v", "press space"):
                for side, xyz in delta.items():
                    if math.hypot(*xyz) > math.sqrt(3):
                        self._blocked.pop(side, None)
            shift = _translation(last)
            if shift and shift[0] in delta:
                side, vector, length = shift
                actual = delta[side]
                # TCP samples are rounded to whole mm. Ignore differences that
                # can be explained by rounding at the two endpoints.
                along = sum(a * b for a, b in zip(actual, vector, strict=True)) / length
                if length - along > math.sqrt(3) or failed:
                    self._blocked[side] = (vector, length)
                    packet["stopped_short"] = {
                        "arm": side,
                        "requested_mm": [round(v, 2) for v in vector],
                        "observed_mm": actual,
                        "shortfall_mm": round(length - along, 2),
                    }
            displacement = last.startswith(("drag ", "drag_z ", "click ", "track ")) or (
                re.match(r"^(?:l|r|left|right) ", last) and not re.search(r" (yaw|pitch|roll) ", last)
            )
            if failed or (displacement and delta and not moved):
                self._stalled = last
                packet["ineffective_request"] = last
            elif last in ("press g", "press v") and (not receipt or receipt.get("status") == "completed"):
                self._stalled = last
            else:
                self._stalled = None
        if self._blocked:
            packet["blocked_srl_directions"] = {
                side: [round(v / length, 3) for v in vector] for side, (vector, length) in self._blocked.items()
            }
        if (
            "surface_gap_mm" in packet
            and active in arms
            and (packet.get("motion") or {}).get("status") not in {"failed", "rejected"}
        ):
            x, y, z = arms[active]["tcp_mm"]
            self._hover = active, x, y, z - packet["surface_gap_mm"]
        if self._hover:
            side, x, y, z = self._hover
            if side != active or side not in arms:
                self._hover = None
                return
            tx, ty, tz = arms[side]["tcp_mm"]
            # The surface was measured in a previous image. Never treat it as a
            # current target after a horizontal displacement or a payload move.
            packet["last_surface"] = {
                "arm": side,
                "tool_minus_surface_z_cm": round((tz - z) / 10, 2),
                "xy_travel_since_click_cm": round(math.hypot(tx - x, ty - y) / 10, 2),
            }

    @property
    def has_surface(self):
        return self._hover is not None

    @property
    def blocked(self):
        return bool(self._blocked)

    def reject_track(self):
        """A failed visual match never authorizes a click at the old coordinates."""
        self._rejected = "Tracking failed. No movement sent. Select a visible stationary point with click."

    def accept(self, request):
        """Reject an unchanged dead step. Never substitute another motion."""
        repeated_direction = False
        if self._blocked and (shift := _translation(request)) and shift[0] in self._blocked:
            vector, length = self._blocked[shift[0]]
            # Different magnitudes in the same direction are still a push.
            dot = sum(a * b for a, b in zip(shift[1], vector, strict=True))
            repeated_direction = math.isclose(dot, length * shift[2])
        if request == self._stalled or repeated_direction:
            self._rejected = "No movement sent. Repeated blocked direction or unchanged grip. Check the readings and change your approach."
            return False
        self._pending = request
        return True

    @property
    def recovery(self):
        # A rejected input is never converted into a model completion.
        return "wait 100"
