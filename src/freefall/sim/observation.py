"""Robot feedback for decision making. Keep simulator diagnostics in operator reports."""

from __future__ import annotations

from .types import ClickSteerResult, SimState

# Select fields explicitly. New simulator diagnostics must never become model
# inputs merely because a native adapter or a remote worker added them.
_STATE = (
    "task_description",
    "step_index",
    "active_arm",
    "step_scale",
    "step_scale_cm",
    "armed",
    "dry_run",
    "e_hold",
    "click_to_steer",
)
_ARM = ("joint_names", "joint_positions", "eef_pos", "eef_quat_wxyz", "gripper_open")
_JOG = ("arm", "remaining_mm", "angle_error_deg", "rotation_error_xyz_deg", "error_mm", "pending")
_PICK = ("arm", "height_above_click_mm", "xy_error_mm", "opening_after_close_pct", "possible_hold")
_RESULT = (
    "ok",
    "dry_run",
    "queued",
    "buffered",
    "steps",
    "camera",
    "u",
    "v",
    "depth_m",
    "eef_before_m",
    "eef_after_m",
    "requested_delta_m",
    "applied_delta_m",
    "steps_executed",
    "motion_pending",
    "remaining_delta_m",
    "goal_error_m",
)


def _select(source, fields):
    return {key: source[key] for key in fields if key in source}


def pick_feedback(pick):
    return _select(pick, _PICK)


def robot_state(state: SimState | dict) -> dict:
    """Export a positive list of robot readings and operator settings."""
    if isinstance(state, SimState):
        state = state.to_dict()
    readings = _select(state, _STATE)
    readings["arms"] = {side: _select(arm, _ARM) for side, arm in state["arms"].items() if side in ("left", "right")}
    readings["objects"] = []  # Compatibility with the original MCP schema.
    meta = state.get("meta") or {}
    shapes = meta.get("camera_shapes")
    if isinstance(shapes, dict):
        readings["camera_shapes"] = {
            name: list(shape)
            for name, shape in shapes.items()
            if name in ("head", "left_wrist", "right_wrist")
            and isinstance(shape, (list, tuple))
            and len(shape) == 2
            and all(type(size) is int and size > 0 for size in shape)
        }
    if state.get("last_command") == "delta" and meta.get("jog"):
        readings["last_jog"] = _select(meta["jog"], _JOG)
    return readings


def execution_feedback(result):
    """An execution acknowledgement cannot certify grasp or task success."""
    if isinstance(result, ClickSteerResult):
        result = result.to_dict()
    if not isinstance(result, dict):
        return None
    data = _select(result, _RESULT)
    if isinstance(result.get("executed"), list):
        data["executed"] = [execution_feedback(step) for step in result["executed"]]
    return data


def robot_packet(snapshot):
    """Project one already captured cockpit packet without polling the robot again."""
    data = {"state": robot_state(snapshot["state"])}
    data["rtc"] = _select(snapshot["rtc"], ("queue_depth", "current_tick", "active_chunk_id"))
    if snapshot.get("motion"):
        data["motion"] = _select(snapshot["motion"], ("id", "status", "code"))
    for key in ("result", "results", "last_click_result"):
        if key in snapshot and (key != "last_click_result" or snapshot[key] is not None):
            data[key] = execution_feedback(snapshot[key])
    return data
