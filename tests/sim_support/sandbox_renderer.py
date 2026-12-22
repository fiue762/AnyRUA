"""NumPy pinhole renderer with metric optical-Z and analytic solid primitives."""

from dataclasses import dataclass
import time
import numpy as np
from freefall.sim.types import ArmState, CameraCalibration, CameraFrame, Serializable
from freefall.sim.camera_math import optical_transform


@dataclass
class SimObject(Serializable):
    object_id: str
    name: str
    label: str
    pos: tuple[float, float, float]
    size: tuple[float, float, float]
    color_rgb: tuple[int, int, int]
    cap_rgb: tuple[int, int, int] | None = None
    shape: str = "bottle"
    grasped_by: str | None = None


@dataclass
class SceneSpec:
    background_rgb: tuple[int, int, int]
    surfaces: list[dict]
    objects: list[SimObject]
    target_zone: dict | None = None


def make_lookat_calibration(
    name: str, width: int, height: int, eye_pos, target_pos, fov_deg: float = 55.0, up=(0, 0, 1)
) -> CameraCalibration:
    """Construct an OpenCV camera; fov_deg is the horizontal field of view."""
    eye = np.asarray(eye_pos, dtype=float)
    forward = np.asarray(target_pos, dtype=float) - eye
    if np.linalg.norm(forward) < 1e-12 or not 0 < fov_deg < 180 or min(width, height) <= 0:
        raise ValueError("Invalid camera geometry")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(forward, np.eye(3)[np.argmin(abs(forward))])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, down, forward))
    transform[:3, 3] = eye
    focal = width / (2 * np.tan(np.deg2rad(fov_deg) / 2))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    return CameraCalibration(name, width, height, intrinsics, transform)


def colorize_segmentation(rgb: np.ndarray, seg: np.ndarray, objects: list[SimObject]) -> np.ndarray:
    """Show stable, high-contrast instance colors against a dark background."""
    result = np.full_like(rgb, (10, 14, 22))
    result[seg == -1] = (100, 120, 145)
    palette = [(70, 240, 130), (255, 75, 80), (255, 220, 50), (80, 180, 255), (220, 100, 255)]
    for index, _ in enumerate(objects, 1):
        result[seg == index] = palette[(index - 1) % len(palette)]
    return result


def render_camera_view(
    calib: CameraCalibration, scene: SceneSpec, arms: dict[str, ArmState], show_segmentation: bool = False
) -> CameraFrame:
    """Intersect pixel rays with solids and retain the nearest positive optical Z.

    Surface dictionaries use world-centred ``pos``, full ``size`` in metres,
    and ``color_rgb``. Objects use the same centre/full-extent convention.
    Rays have camera Z=1, so intersection parameters are metric depth directly.
    """
    h, w = calib.height, calib.width
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[:] = np.clip(
        np.asarray(scene.background_rgb)[None, None, :] * np.linspace(1.06, 0.91, h)[:, None, None], 0, 255
    )
    depth = np.full((h, w), np.inf, dtype=np.float32)
    seg = np.zeros((h, w), dtype=np.int32)
    transform = optical_transform(calib)
    yy, xx = np.mgrid[:h, :w]
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    rays = (pixels @ np.linalg.inv(calib.intrinsics).T) @ transform[:3, :3].T
    eye = transform[:3, 3]

    def solid(pos, size, color, instance: int, rounded: bool = False, rotation=None) -> None:
        """Rasterize a box or ellipsoid, including cameras inside a solid."""
        basis = np.eye(3) if rotation is None else rotation
        origin = (eye - np.asarray(pos)) @ basis
        direction = rays @ basis
        half = np.maximum(np.asarray(size) / 2, 1e-5)
        with np.errstate(divide="ignore", invalid="ignore"):
            if rounded:
                scaled = direction / half
                offset = origin / half
                a = np.sum(scaled * scaled, axis=-1)
                b = np.sum(scaled * offset, axis=-1)
                c = np.sum(offset * offset) - 1
                discriminant = b * b - a * c
                root = np.sqrt(np.maximum(discriminant, 0))
                near, far = (-b - root) / a, (-b + root) / a
                distance = np.where(near > 1e-4, near, far)
                valid = discriminant >= 0
            else:
                first = (-half - origin) / direction
                second = (half - origin) / direction
                near = np.max(np.minimum(first, second), axis=-1)
                far = np.min(np.maximum(first, second), axis=-1)
                distance = np.where(near > 1e-4, near, far)
                valid = far >= near
        mask = valid & (distance > 1e-4) & (distance < depth)
        if not np.any(mask):
            return
        points = origin + direction[mask] * distance[mask, None]
        if rounded:
            normals = points / (half * half)
        else:
            normals = np.zeros_like(points)
            axis = np.argmax(abs(points / half), axis=1)
            normals[np.arange(len(points)), axis] = np.sign(points[np.arange(len(points)), axis])
        normals = normals @ basis.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        light = np.array([-0.4, -0.3, 0.85])
        shade = 0.62 + 0.38 * np.maximum(normals @ light, 0)
        view = -rays[mask]
        view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-12)
        half_vec = view + light
        half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-12)
        specular = np.maximum(np.sum(normals * half_vec, axis=1), 0) ** 18
        sheen = 48 if instance == -1 else 65 if rounded else 12
        rgb[mask] = np.clip(np.asarray(color) * shade[:, None] + sheen * specular[:, None], 0, 255).astype(np.uint8)
        depth[mask] = distance[mask]
        seg[mask] = instance

    for surface in [*scene.surfaces, *([scene.target_zone] if scene.target_zone else [])]:
        solid(surface["pos"], surface["size"], surface.get("color_rgb", (160, 170, 175)), 0)
    for index, obj in enumerate(scene.objects, 1):
        pos, size = np.array(obj.pos), np.array(obj.size)
        if obj.shape not in ("bottle", "bowl", "plate", "cube", "mug", "peg"):
            raise ValueError(f"Unknown object shape: {obj.shape}")
        solid(pos, size, obj.color_rgb, index, obj.shape != "cube")
        if obj.shape == "bottle":
            solid(pos + [0, 0, size[2] * 0.43], size * [0.48, 0.48, 0.18], obj.cap_rgb or (235, 235, 235), index)
            solid(pos, size * [1.005, 1.005, 0.36], (235, 240, 230), index, True)
        elif obj.shape == "mug":
            solid(pos + [size[0] * 0.55, 0, 0], size * [0.35, 0.25, 0.6], obj.color_rgb, index, True)
        elif obj.shape in ("bowl", "plate"):
            solid(
                pos + [0, 0, size[2] * 0.2],
                size * [0.8, 0.8, 0.35],
                tuple(int(c * 0.7) for c in obj.color_rgb),
                index,
                True,
            )
    for arm in arms.values():
        for start, end in zip(arm.link_positions, arm.link_positions[1:]):
            start, end = np.asarray(start), np.asarray(end)
            delta = end - start
            length = np.linalg.norm(delta)
            if length < 1e-8:
                continue
            z = delta / length
            x = np.cross(z, np.eye(3)[np.argmin(abs(z))])
            x /= np.linalg.norm(x)
            basis = np.column_stack((x, np.cross(z, x), z))
            solid((start + end) / 2, [0.045, 0.045, length + 0.045], (110, 122, 140), -1, True, basis)
        qw, qx, qy, qz = arm.eef_quat_wxyz
        basis = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        opening = 0.012 + 0.045 * np.clip(arm.gripper_open, 0, 1)
        for side in (-1, 1):
            position = np.asarray(arm.eef_pos) + basis @ [side * opening, 0, 0.035]
            solid(position, [0.012, 0.025, 0.07], (28, 33, 42), -1, rotation=basis)
    if show_segmentation:
        rgb = colorize_segmentation(rgb, seg, scene.objects)
    return CameraFrame(calib.name, rgb, depth, seg, calib, time.time())
