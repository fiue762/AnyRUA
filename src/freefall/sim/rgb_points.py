"""Optional head-camera landmarks from the same JPEG sent to the vision model."""

from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage


def _landmarks(rgb):
    """Return up to 16 prominent regions, ordered by area, without task or scene labels."""
    h, w = rgb.shape[:2]
    value = rgb.max(axis=2)
    chroma = value - rgb.min(axis=2)
    colored = (chroma > 40) & (chroma > 0.22 * value)
    dominant = rgb.argmax(axis=2)
    masks = [colored & (dominant == channel) for channel in range(3)]
    neutral = ~colored
    masks.extend([neutral & (value < 65), neutral & (value >= 65) & (value <= 216), neutral & (value > 216)])
    points = []
    for mask in masks:
        labels, _ = ndimage.label(ndimage.binary_opening(mask, iterations=2))
        sizes = np.bincount(labels.ravel())
        for label, (ys, xs) in enumerate(ndimage.find_objects(labels), start=1):
            # A robot link or viewport frame can touch the edge. Do not
            # promote the centroid of a partially visible region as a target.
            if xs.start == 0 or ys.start == 0 or xs.stop == w or ys.stop == h:
                continue
            area = sizes[label]
            if not max(25, 0.00025 * w * h) <= area <= 0.20 * w * h:
                continue
            y, x = np.nonzero(labels[ys, xs] == label)
            y += ys.start
            x += xs.start
            # Prefer the bright part of a region. A centroid can fall inside a hole.
            light = value[y, x]
            keep = light >= np.percentile(light, 90) - 10
            px, py = round(x[keep].mean()), round(y[keep].mean())
            if labels[py, px] != label:
                continue
            color = np.median(rgb[y[keep], x[keep]], axis=0)
            points.append((area, [px, py, *map(int, color)]))
    return [point for _, point in sorted(points, reverse=True)[:16]]


def head_rgb_points(jpeg, rect):
    """Return [screen x, screen y, red, green, blue] in cockpit pixels."""
    try:
        with Image.open(BytesIO(jpeg)) as image:
            if image.size != (1280, 720):
                return []
            crop = image.crop((rect.x, rect.y, rect.x + rect.w, rect.y + rect.h))
            rgb = np.asarray(crop.convert("RGB"))
    except OSError:
        return []
    return [[x + rect.x, y + rect.y, *color] for x, y, *color in _landmarks(rgb)]
