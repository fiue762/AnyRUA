"""Re-locate a user-selected patch between two RGB images, without scene labels."""

from __future__ import annotations

import numpy as np


def _match(source, current, x, y, radius, reach):
    from scipy.signal import fftconvolve
    from scipy.ndimage import uniform_filter

    h, w = source.shape[:2]
    if min(x, y, w - x - 1, h - y - 1) < radius:
        return None
    k = radius * 2 + 1
    tile = source[y - radius : y + radius + 1, x - radius : x + radius + 1].astype(np.float32)
    # The reference may have JPEG chroma subsampling, the camera may supply raw RGB.
    tile = uniform_filter(tile, (3, 3, 1))
    tile -= tile.mean((0, 1))
    energy = float(np.sum(tile**2))
    if energy < 3 * k**2 * 10**2:
        return None
    x0, y0 = max(x - reach - radius, 0), max(y - reach - radius, 0)
    window = current[y0 : y + reach + radius + 1, x0 : x + reach + radius + 1].astype(np.float32)
    # Zero-mean normalized cross correlation, using RGB for the appearance
    # check. Reject repeated patterns instead of jumping to a similar object.
    window = uniform_filter(window, (3, 3, 1))
    size = (k, k, 1)
    variance = uniform_filter(window**2, size) - uniform_filter(window, size) ** 2
    local = variance[radius:-radius, radius:-radius].sum(axis=2) * k**2
    scores = fftconvolve(window, tile[::-1, ::-1], axes=(0, 1), mode="valid").sum(axis=2)
    scores /= np.sqrt(energy * np.maximum(local, 1))
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[row, col]
    scores[max(0, row - radius) : row + radius + 1, max(0, col - radius) : col + radius + 1] = -1
    if best < 0.72 or best - scores.max() < 0.09:
        return None
    return int(x0 + col + radius), int(y0 + row + radius)


def track_pixel(reference, current, x: int, y: int) -> tuple[int, int] | None:
    """Follow one textured point in a fixed camera. Reject weak or non-reversible matches."""
    if reference.shape != current.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("Expected matching RGB frames")
    h, w = reference.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return None
    radius = max(6, min(24, round(min(w, h) * 0.04)))
    reach = min(240, round(w * 0.32))
    match = _match(reference, current, x, y, radius, reach)
    if match is None:
        return None
    back = _match(current, reference, *match, radius, reach)
    if back is None or np.hypot(back[0] - x, back[1] - y) > 3:
        return None
    return match


class TrackedApproach:
    """Recheck the original feature in a fixed head camera, never a drifting template."""

    def __init__(self, frame, u, v, point, side):
        from .camera_math import optical_transform

        self.rgb = frame.rgb.copy()
        self.pixel = (round(u), round(v))
        self.subpixel = (u - self.pixel[0], v - self.pixel[1])
        self.origin = point.copy()
        self.point = point.copy()
        self.side = side
        self.transform = optical_transform(frame.calibration)
        self.intrinsics = np.copy(frame.calibration.intrinsics)
        self.checks = self.updates = 0
        self.lost = False

    def update(self, frame):
        from .camera_math import camera_target, optical_transform

        if self.lost:
            return None
        self.checks += 1
        if (
            frame.name != "head"
            or frame.rgb.shape != self.rgb.shape
            or not np.allclose(optical_transform(frame.calibration), self.transform)
            or not np.allclose(frame.calibration.intrinsics, self.intrinsics)
        ):
            self.lost = True
            return None
        pixel = track_pixel(self.rgb, frame.rgb, *self.pixel)
        if pixel is None:
            self.lost = True
            return None
        try:
            point, _ = camera_target(frame, pixel[0] + self.subpixel[0], pixel[1] + self.subpixel[1])
        except (ValueError, np.linalg.LinAlgError):
            self.lost = True
            return None
        # Never follow a depth jump onto the approaching gripper. Limit
        # travel per frame and per command, and keep the original hover Z.
        distance = np.linalg.norm(point[:2] - self.point[:2])
        if (
            abs(point[2] - self.origin[2]) > 0.012
            or distance > 0.035
            or np.linalg.norm(point[:2] - self.origin[:2]) > 0.09
        ):
            self.lost = True
            return None
        if distance < 0.002 or (pixel == self.pixel and self.updates == 0):
            return None
        self.point[:2] = point[:2]
        self.updates += 1
        return self.point.copy()
