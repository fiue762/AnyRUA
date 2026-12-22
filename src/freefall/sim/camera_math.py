"""Metric optical-Z geometry; extrinsics map native camera coordinates to world."""

from __future__ import annotations
import numpy as np
from .types import CameraCalibration

CONVENTION_TRANSFORMS = {
    "opencv": np.eye(4),
    "opengl": np.diag([1.0, -1.0, -1.0, 1.0]),
    "sapien": np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
}


def optical_transform(calib: CameraCalibration) -> np.ndarray:
    return np.asarray(calib.extrinsics_world_from_cam) @ CONVENTION_TRANSFORMS[calib.convention]


def sample_robust_depth(
    depth_map: np.ndarray, u: float, v: float, radius: int = 3, min_depth: float = 0.05, max_depth: float = 8.0
) -> float | None:
    if depth_map.ndim != 2 or radius < 0:
        raise ValueError("Expected a 2D depth map and nonnegative radius")
    h, w = depth_map.shape
    if not (np.isfinite(u) and np.isfinite(v) and 0 <= u < w and 0 <= v < h):
        return None
    x, y = int(round(u)), int(round(v))
    patch = depth_map[max(0, y - radius) : min(h, y + radius + 1), max(0, x - radius) : min(w, x + radius + 1)]
    valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
    return float(np.percentile(valid, 35)) if valid.size else None


def unproject_pixel_to_world(
    u: float,
    v: float,
    depth_m: float | None,
    calib: CameraCalibration,
    fallback_plane_z: float | None = None,
    fallback_ref_point: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    transform = optical_transform(calib)
    ray = np.linalg.solve(calib.intrinsics, [u, v, 1.0])
    ray = ray / ray[2]
    origin = transform[:3, 3]
    direction = transform[:3, :3] @ ray
    if depth_m is None:
        if fallback_plane_z is not None:
            normal, point = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, fallback_plane_z])
        elif fallback_ref_point is not None:
            normal, point = transform[:3, 2], np.asarray(fallback_ref_point)
        else:
            raise ValueError("Missing depth requires a fallback plane")
        denominator = float(normal @ direction)
        if abs(denominator) < 1e-12:
            raise ValueError("Ray parallel to fallback plane")
        depth_m = float(normal @ (point - origin) / denominator)
    if not np.isfinite(depth_m) or depth_m <= 0:
        raise ValueError("Depth must be finite and positive")
    return origin + direction * depth_m, float(depth_m)


def camera_target(frame, u: float, v: float) -> tuple[np.ndarray, float]:
    """Deproject the selected surface. Invalid samples must never invent a target."""
    h, w = frame.rgb.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError("Point outside camera image")
    if frame.depth is None or frame.depth.shape != (h, w):
        raise ValueError("Missing or misaligned camera depth")
    depth = sample_robust_depth(frame.depth, u, v, radius=1)
    if depth is None:
        raise ValueError("No valid depth at clicked pixel")
    target, _ = unproject_pixel_to_world(u, v, depth, frame.calibration)
    if not np.isfinite(target).all():
        raise ValueError("Invalid camera calibration")
    return target, depth


def approach_clearance(frame, point: np.ndarray, *, radius_m=0.075, hover_m=0.09) -> float:
    """Leave vertical clearance for open fingers above nearby observed surfaces."""
    if frame.name != "head":
        return hover_m
    depth = frame.depth
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    if not len(rows):
        return hover_m
    rays = np.column_stack((cols, rows, np.ones_like(rows))) @ np.linalg.inv(frame.calibration.intrinsics).T
    pose = optical_transform(frame.calibration)
    delta = (rays * depth[rows, cols, None]) @ pose[:3, :3].T + (pose[:3, 3] - point)
    nearby = (np.sum(delta[:, :2] ** 2, axis=1) < radius_m**2) & (delta[:, 2] > -0.01)
    if np.count_nonzero(nearby) < 12:
        return hover_m
    top = np.percentile(delta[nearby, 2], 95)
    return float(np.clip(top + 0.045, hover_m, 0.20))


def centre_grasp_patch(frame, u: float, v: float, point: np.ndarray, depth: float) -> np.ndarray:
    """Centre a pinch on a compact, horizontal depth patch containing the click.

    Only the visible surface under the cursor is eligible. Keep the exact
    ray for edges, vertical faces, unbounded surfaces and ambiguous samples.
    """
    k = np.asarray(frame.calibration.intrinsics)
    radius = int(np.clip(np.ceil(max(k[0, 0], k[1, 1]) * 0.085 / depth), 8, 96))
    x, y = round(u), round(v)
    x0, y0 = max(x - radius, 0), max(y - radius, 0)
    patch = frame.depth[y0 : y + radius + 1, x0 : x + radius + 1]
    rows, cols = patch.shape
    if not (0 <= y - y0 < rows and 0 <= x - x0 < cols):
        return point
    yy, xx = np.indices(patch.shape)
    rays = np.stack([xx + x0, yy + y0, np.ones_like(xx)], axis=-1) @ np.linalg.inv(k).T
    transform = optical_transform(frame.calibration)
    valid = np.isfinite(patch) & (patch > 0)
    world = (rays * np.where(valid, patch, 0)[..., None]) @ transform[:3, :3].T + transform[:3, 3]
    mask = valid & (np.abs(world[..., 2] - point[2]) < 0.003)
    if not mask[y - y0, x - x0]:
        return point
    # Grow only the connected patch, never search for a nearby object.
    stack = [(y - y0, x - x0)]
    mask[y - y0, x - x0] = False
    samples = []
    while stack:
        r, c = stack.pop()
        if r in (0, rows - 1) or c in (0, cols - 1):
            return point
        samples.append(world[r, c, :2])
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if mask[r + dr, c + dc]:
                mask[r + dr, c + dc] = False
                stack.append((r + dr, c + dc))
    if len(samples) < 16:
        return point
    lower, upper = np.percentile(samples, [2, 98], axis=0)
    if np.any(upper - lower < 0.012) or np.any(upper - lower > 0.085):
        return point
    centre = (lower + upper) / 2
    if np.linalg.norm(centre - point[:2]) > 0.020:
        return point
    if np.min(np.linalg.norm(np.asarray(samples) - centre, axis=1)) > 0.004:
        return point
    return np.r_[centre, point[2]]


def project_world_to_pixel(world_pos: np.ndarray, calib: CameraCalibration) -> tuple[float, float, float] | None:
    optical = np.linalg.solve(optical_transform(calib), np.r_[world_pos, 1.0])[:3]
    if not np.all(np.isfinite(optical)) or optical[2] <= 1e-4:
        return None
    pixel = calib.intrinsics @ optical
    return float(pixel[0] / pixel[2]), float(pixel[1] / pixel[2]), float(optical[2])


def compute_displacement_and_clamp(
    current_eef: np.ndarray,
    world_target: np.ndarray,
    step_scale_cm: float,
    approach_offset: np.ndarray | None = None,
    direct: bool = False,
    max_direct_m: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(world_target) + (0 if approach_offset is None else approach_offset) - current_eef
    limit = max_direct_m if direct else step_scale_cm / 100
    if limit < 0 or not np.all(np.isfinite(raw)):
        raise ValueError("Invalid displacement or step limit")
    return raw, raw * min(1.0, limit / max(float(np.linalg.norm(raw)), 1e-15))
