"""Serial revolute chains with exact world-frame geometric Jacobians."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .types import Serializable


@dataclass
class JointSpec:
    name: str
    axis: tuple[float, float, float]
    offset: tuple[float, float, float]
    lower: float
    upper: float
    rest: float


@dataclass
class IKResult(Serializable):
    joint_target: np.ndarray
    residual_m: float
    converged: bool
    iterations: int


class KinematicChain:
    def __init__(self, base_pos: np.ndarray, base_rot: np.ndarray, joints: list[JointSpec], tcp_offset: np.ndarray):
        self.base_pos = np.asarray(base_pos, dtype=float)
        self.base_rot = np.asarray(base_rot, dtype=float)
        self.joints = joints
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)

    def _walk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
        if len(q) != len(self.joints):
            raise ValueError("Joint vector length mismatch")
        p, r = self.base_pos.copy(), self.base_rot.copy()
        origins, axes = [], []
        for joint, angle in zip(self.joints, q):
            axis = np.asarray(joint.axis, dtype=float)
            axis /= np.linalg.norm(axis)
            p = p + r @ joint.offset
            origins.append(p.copy())
            axes.append(r @ axis)
            r = r @ Rotation.from_rotvec(axis * angle).as_matrix()
        return p + r @ self.tcp_offset, r, origins, axes

    def forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        p, r, origins, _ = self._walk(q)
        return p, r, [self.base_pos.copy(), *origins, p.copy()]

    def geometric_jacobian(self, q: np.ndarray) -> np.ndarray:
        p, _, origins, axes = self._walk(q)
        return np.vstack((np.array([np.cross(a, p - o) for a, o in zip(axes, origins)]).T, np.array(axes).T))

    def joint_margin_mm(self, q: np.ndarray) -> float:
        """Conservative angular-limit clearance expressed at a 100 mm lever arm."""
        return float(min(min(x - j.lower, j.upper - x) for x, j in zip(q, self.joints)) * 100)


def solve_dls_ik(
    chain: KinematicChain,
    q_init: np.ndarray,
    target_pos: np.ndarray,
    target_rot: np.ndarray | None = None,
    damping: float = 0.04,
    max_iters: int = 80,
    tol_pos: float = 1e-3,
    nullspace_gain: float = 0.08,
    step_limit: float = 0.3,
) -> IKResult:
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    rest = np.array([j.rest for j in chain.joints])
    q = np.clip(np.asarray(q_init, dtype=float), lower, upper)
    for iteration in range(max_iters):
        p, r, _ = chain.forward_kinematics(q)
        error = np.asarray(target_pos) - p
        residual = float(np.linalg.norm(error))
        rotation_error = np.zeros(3) if target_rot is None else Rotation.from_matrix(target_rot @ r.T).as_rotvec()
        if residual < tol_pos and np.linalg.norm(rotation_error) < 0.01:
            return IKResult(q, residual, True, iteration)
        jac = chain.geometric_jacobian(q)
        if target_rot is None:
            jac = jac[:3]
        else:
            error = np.r_[error, rotation_error]
        inverse = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(len(error)), np.eye(len(error)))
        # Exact orthogonal null-space projection keeps posture bias out of the task.
        dq = inverse @ error + nullspace_gain * (np.eye(len(q)) - np.linalg.pinv(jac) @ jac) @ (rest - q)
        dq *= min(1.0, step_limit / max(float(np.linalg.norm(dq)), 1e-12))
        q = np.clip(q + dq, lower, upper)
    residual = float(np.linalg.norm(np.asarray(target_pos) - chain.forward_kinematics(q)[0]))
    return IKResult(q, residual, False, max_iters)


def interpolate_trajectory(q_start: np.ndarray, q_end: np.ndarray, n_steps: int = 8) -> list[np.ndarray]:
    if n_steps < 2:
        raise ValueError("At least two samples are required")
    return [
        np.asarray(q_start) + (10 * s**3 - 15 * s**4 + 6 * s**5) * (np.asarray(q_end) - q_start)
        for s in np.linspace(0, 1, n_steps)
    ]


def rotation_matrix_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a rotation matrix to a unit scalar-first quaternion."""
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return float(w), float(x), float(y), float(z)


def make_franka_panda_chain(base_pos: np.ndarray | None = None) -> KinematicChain:
    """Panda geometry in parallel zero-pose joint frames (metres/radians)."""
    axes = [(0, 0, 1), (0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)]
    offsets = [(0, 0, 0.333), (0, 0, 0), (0, 0, 0.316), (0.0825, 0, 0), (-0.0825, 0, 0.384), (0, 0, 0), (0.088, 0, 0)]
    lower = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
    upper = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
    rest = [0, -0.3, 0, -1.8, 0, 1.5, 0]
    joints = [JointSpec(f"panda_joint{i + 1}", axes[i], offsets[i], lower[i], upper[i], rest[i]) for i in range(7)]
    base = np.array([-0.56, 0, 0.91]) if base_pos is None else base_pos
    return KinematicChain(base, np.eye(3), joints, np.array([0, 0, -0.107]))


def make_dual_arm_chain(arm_id: str, style: str = "robodojo") -> KinematicChain:
    """Seven-axis shoulder/elbow/wrist arm with 0.8 m total reach."""
    if arm_id not in ("left", "right"):
        raise ValueError("arm_id must be left or right")
    if style != "robodojo":
        raise ValueError("Unsupported dual-arm style")
    axes = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    lengths = [0, 0, 0.10, 0.28, 0.26, 0.06, 0.04]
    rest = [0, -0.5, 0.2, 1.2, 0, -0.7, 0]
    joints = [
        JointSpec(f"{arm_id}_joint{i + 1}", axis, (lengths[i], 0, 0), -2.9, 2.9, rest[i]) for i, axis in enumerate(axes)
    ]
    return KinematicChain(
        np.array([0, 0.26 if arm_id == "left" else -0.26, 0.98]), np.eye(3), joints, np.array([0.06, 0, 0])
    )
