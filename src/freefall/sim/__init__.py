"""Spatial geometry and serial-chain inverse kinematics for simulation."""

from .types import CameraCalibration, CameraFrame
from .camera_math import (
    sample_robust_depth,
    unproject_pixel_to_world,
    project_world_to_pixel,
    compute_displacement_and_clamp,
)
from .ik import JointSpec, KinematicChain, IKResult, solve_dls_ik, interpolate_trajectory

from .adapters import (
    SimEnvAdapter,
    LiberoAdapter,
    RoboTwinAdapter,
    RoboDojoAdapter,
    create_adapter,
    list_benchmarks,
    BENCHMARKS,
)

__all__ = [
    "CameraCalibration",
    "CameraFrame",
    "sample_robust_depth",
    "unproject_pixel_to_world",
    "project_world_to_pixel",
    "compute_displacement_and_clamp",
    "JointSpec",
    "KinematicChain",
    "IKResult",
    "solve_dls_ik",
    "interpolate_trajectory",
]

from .types import ArmState, SimState, ClickSteerResult
from .ik import rotation_matrix_to_quat_wxyz, make_franka_panda_chain, make_dual_arm_chain
from .srl import SRLMotion, SRLMacro, SRLClick, SRLSetting, SRLCommand, parse_srl

__all__ += [
    "ArmState",
    "SimState",
    "ClickSteerResult",
    "rotation_matrix_to_quat_wxyz",
    "make_franka_panda_chain",
    "make_dual_arm_chain",
    "SRLMotion",
    "SRLMacro",
    "SRLClick",
    "SRLSetting",
    "SRLCommand",
    "parse_srl",
]

__all__ += [
    "SimEnvAdapter",
    "LiberoAdapter",
    "RoboTwinAdapter",
    "RoboDojoAdapter",
    "create_adapter",
    "list_benchmarks",
    "BENCHMARKS",
]
