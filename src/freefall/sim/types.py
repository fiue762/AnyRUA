"""Serializable simulation camera contracts."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any
import numpy as np


class Serializable:
    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [convert(v) for v in value]
            return value

        return convert(asdict(self))


@dataclass
class CameraCalibration(Serializable):
    name: str
    width: int
    height: int
    intrinsics: np.ndarray
    extrinsics_world_from_cam: np.ndarray
    convention: str = "opencv"


@dataclass
class CameraFrame(Serializable):
    name: str
    rgb: np.ndarray
    depth: np.ndarray | None
    segmentation: np.ndarray | None
    calibration: CameraCalibration
    timestamp_s: float


@dataclass
class ArmState(Serializable):
    arm_id: str
    joint_positions: list[float]
    joint_names: list[str]
    eef_pos: tuple[float, float, float]
    eef_quat_wxyz: tuple[float, float, float, float]
    gripper_open: float
    grasp_locked: bool
    grasped_object: str | None
    tau_score: float
    alignment_ready: bool
    margin_mm: float
    link_positions: list[list[float]]
    aligned_object: str | None = None


@dataclass
class SimState(Serializable):
    benchmark: str
    backend: str
    engine_label: str
    task_name: str
    task_description: str
    step_index: int
    arms: dict[str, ArmState]
    active_arm: str
    step_scale: str
    step_scale_cm: float
    armed: bool
    dry_run: bool
    e_hold: bool
    click_to_steer: bool
    show_segmentation: bool
    success: bool
    last_command: str
    last_delta_cm: tuple[float, float, float] | None
    target_world_pos: dict[str, list[float]]
    target_uv_proj: dict[str, dict[str, list[float]]]
    objects: list[dict]
    hz: float
    available_arms: list[str]
    available_tasks: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClickSteerResult(Serializable):
    ok: bool
    camera: str
    u: float
    v: float
    depth_m: float | None
    world_target_m: list[float]
    eef_before_m: list[float]
    eef_after_m: list[float]
    requested_delta_m: list[float]
    applied_delta_m: list[float]
    ik_joint_target: list[float]
    ik_residual_m: float
    steps_executed: int
    dry_run: bool
    message: str
