"""Small controller-local history of command execution, never task outcomes."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import OrderedDict


def _failure(exc):
    # Workers send a string across the RPC boundary. Map only known errors to
    # public codes. Never forward exception text, debug data or scene contents.
    message = str(exc).lower()
    if isinstance(exc, asyncio.CancelledError):
        return "interrupted", "interrupted"
    if isinstance(exc, TimeoutError) or "rtc safety limit" in message or "timed out" in message:
        return "timeout", "timeout"
    if "could not plan" in message or "planning failed" in message:
        return "failed", "planning_failed"
    if "episode ended" in message or "terminated episode" in message:
        return "failed", "episode_ended"
    if "feedback" in message:
        return "failed", "feedback_unavailable"
    if isinstance(exc, (ValueError, KeyError, TypeError, OverflowError)) or message.startswith(
        ("no valid depth", "point outside camera", "unknown arm", "unknown macro", "invalid camera calibration")
    ):
        return "rejected", "invalid_action"
    return "failed", "execution_failed"


class MotionHistory:
    """Mutated only under the controller lock. Terminal receipts are immutable."""

    def __init__(self):
        self._finished = OrderedDict()
        self.active = None
        self._deadline = None
        self._acknowledged = False

    def get(self, motion_id=None):
        if motion_id is None:
            motion_id = self.active or next(reversed(self._finished), None)
        if motion_id is None:
            return None
        if motion_id == self.active:
            return dict(id=motion_id, status="running", code="pending")
        if motion_id in self._finished:
            status, code = self._finished[motion_id]
            return dict(id=motion_id, status=status, code=code)
        return None

    def _finish(self, motion_id, status, code):
        if motion_id is None:
            # Standalone receipt, e.g. an invalid request or a scale change.
            # It must not disturb a previously accepted motion.
            motion_id = secrets.token_hex(12)
        elif motion_id == self.active:
            self.active = self._deadline = None
            self._acknowledged = False
        else:
            return self.get(motion_id)
        self._finished[motion_id] = (status, code)
        if len(self._finished) > 128:
            self._finished.popitem(last=False)
        return self.get(motion_id)

    def begin(self, timeout_s=60):
        if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 600:
            raise ValueError("Invalid motion timeout")
        self.interrupt()
        self.active = secrets.token_hex(12)
        self._deadline = time.monotonic() + timeout_s
        return self.active

    def ack(self, motion_id, result, rtc, *, state=None):
        """Receipt of a command is distinct from draining its control queue."""
        if motion_id is None or self.active != motion_id:
            return self.get(motion_id)
        if hasattr(result, "to_dict"):
            result = result.to_dict()
        result = result if isinstance(result, dict) else {}
        if state is not None and state.e_hold:
            return self._finish(motion_id, "rejected", "held")
        if result.get("dry_run") or (state is not None and state.dry_run):
            return self._finish(motion_id, "rejected", "dry_run")
        if state is not None and not state.armed:
            return self._finish(motion_id, "rejected", "disabled")
        if result.get("ok") is False or any(
            isinstance(step, dict) and step.get("ok") is False for step in result.get("executed", ())
        ):
            return self._finish(motion_id, "rejected", "blocked")
        self._acknowledged = True
        return self.observe(rtc, state)

    def observe(self, rtc, state=None):
        if self.active and self._acknowledged:
            if state is not None and (state.e_hold or not state.armed or state.dry_run):
                return self.interrupt()
            if rtc.get("queue_depth") == 0:
                return self._finish(self.active, "completed", "completed")
        return self.get()

    def expire(self):
        if self.active and time.monotonic() >= self._deadline:
            return self._finish(self.active, "timeout", "timeout")
        return None

    def interrupt(self, motion_id=None):
        if self.active and (motion_id is None or motion_id == self.active):
            return self._finish(self.active, "interrupted", "interrupted")
        return None

    def fail(self, motion_id, exc):
        return self._finish(motion_id, *_failure(exc))

    def busy(self):
        return self._finish(None, "rejected", "busy")

    def control(self):
        return self._finish(None, "completed", "completed")
