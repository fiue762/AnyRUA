"""Deterministic hard-prefix real-time trajectory scheduling."""

from dataclasses import dataclass, replace
import numpy as np


@dataclass
class ActionWaypoint:
    q: np.ndarray | None = None
    eef_target: np.ndarray | None = None
    gripper_open: float | None = None
    macro_hook: str | None = None


@dataclass
class ActionChunk:
    chunk_id: int
    arm: str
    created_tick: int
    waypoints: list[ActionWaypoint]
    label: str = ""


def cubic_hermite_segment(p0, p1, v0, v1, n_steps):
    """Sample a segment excluding its start; velocities are per tick."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    t = np.arange(1, n_steps + 1, dtype=float)[:, None] / n_steps
    p0, p1, v0, v1 = map(np.asarray, (p0, p1, v0, v1))
    return (
        (2 * t**3 - 3 * t**2 + 1) * p0
        + (t**3 - 2 * t**2 + t) * n_steps * v0
        + (-2 * t**3 + 3 * t**2) * p1
        + (t**3 - t**2) * n_steps * v1
    )


class RTCScheduler:
    def __init__(self, hz=30.0, fixed_prefix=4, blend_horizon=6, max_delay_ticks=24):
        self.hz = hz
        self.fixed_prefix = fixed_prefix
        self.blend_horizon = blend_horizon
        self.max_delay_ticks = max_delay_ticks
        self.current_tick = 0
        self.active_chunk_id = 0
        self.queue = []
        self.handoff_count = 0
        self.discarded_stale = 0
        self.last_handoff_tick = None
        self.last_delay_ticks = 0

    def submit_chunk(self, new_waypoints, request_tick=None, label=""):
        self.last_delay_ticks = max(0, self.current_tick - request_tick) if request_tick is not None else 0
        if request_tick is not None and self.last_delay_ticks >= self.max_delay_ticks and self.queue:
            self.discarded_stale += 1
            return dict(accepted=False, reason="stale_chunk", **self.status())
        k = min(self.fixed_prefix, len(self.queue))
        b = min(self.blend_horizon, len(self.queue) - k, len(new_waypoints))
        blended = []
        segments = {}
        if k and b:
            for field in ("q", "eef_target"):
                start = getattr(self.queue[k - 1], field)
                # A short replacement has no extra, unblended waypoint.
                # Its last sample must still reach the requested target.
                end_index = min(b, len(new_waypoints) - 1)
                end = getattr(new_waypoints[end_index], field)
                prev = getattr(self.queue[k - 2], field) if k > 1 else start
                if start is not None and end is not None and prev is not None:
                    segments[field] = cubic_hermite_segment(start, end, start - prev, np.zeros_like(end), end_index + 1)
        for i in range(b):
            new = new_waypoints[i]
            blended.append(replace(new, **{field: values[i] for field, values in segments.items()}))
        self.queue = self.queue[:k] + blended + list(new_waypoints[b:])
        self.active_chunk_id += 1
        self.handoff_count += 1
        self.last_handoff_tick = self.current_tick + k
        return dict(accepted=True, **self.status())

    def pop_next(self):
        self.current_tick += 1
        return self.queue.pop(0) if self.queue else None

    def has_pending(self):
        return bool(self.queue)

    def clear(self):
        self.queue.clear()

    def status(self):
        return {
            k: getattr(self, k)
            for k in (
                "hz",
                "fixed_prefix",
                "blend_horizon",
                "active_chunk_id",
                "current_tick",
                "handoff_count",
                "discarded_stale",
                "last_handoff_tick",
                "last_delay_ticks",
            )
        } | {"queue_depth": len(self.queue)}


def build_cartesian_arc_waypoints(chain, q_start, target_pos, gripper_open=None, lift_clearance_m=0.06, n_steps=16):
    from .ik import solve_dls_ik

    q = np.array(q_start, copy=True)
    start = chain.forward_kinematics(q)[0]
    target = np.asarray(target_pos)
    clearance = 0 if np.linalg.norm(target - start) < 0.06 else lift_clearance_m
    result = []
    for u in np.linspace(0, 1, n_steps + 1)[1:]:
        s = 10 * u**3 - 15 * u**4 + 6 * u**5
        p = start + (target - start) * s + np.array([0, 0, 4 * clearance * s * (1 - s)])
        q = solve_dls_ik(chain, q, p).joint_target
        result.append(ActionWaypoint(q.copy(), p, gripper_open))
    return result
