"""Render smooth hand-shape guides in a mirrored capture preview."""

from functools import lru_cache
from math import cos, radians, sin

import cv2
import numpy as np

# The order matches the approved mapping in docs/chord-mapping.md.
POSES = {
    "count_1": ("Extend index finger", "C", "Minor seventh"),
    "count_2": ("Extend index and middle fingers", "D", "Suspended second"),
    "count_3": ("Extend index, middle and ring fingers", "E", "Suspended fourth"),
    "count_4": ("Extend four fingers, fold thumb", "F", "Diminished"),
    "count_5": ("Open palm, extend all five digits", "G", "Augmented"),
    "pinch_index": ("Pinch thumb to index", "A", "Major"),
    "pinch_middle": ("Pinch thumb to middle", "B", "Minor"),
    "pinch_ring": ("Pinch thumb to ring", "B-flat", "Dominant seventh"),
    "pinch_pinky": ("Pinch thumb to pinky", "F-sharp", "Added ninth"),
    "none": ("Relax into a loose fist", "Neutral", "Neutral"),
}

GUIDE_COLOR = (232, 205, 130)
OUTLINE_COLOR = (255, 246, 224)
CONTACT_COLOR = (120, 225, 255)

Point2 = tuple[float, float]

# A right hand seen palm-first in the mirrored preview, in palm-width units.
# The thumb sits on the screen's left, and the y axis points down.
_PALM_CONTROL: tuple[Point2, ...] = (
    (-0.11, 0.43),
    (-0.12, 0.31),
    (-0.21, 0.16),
    (-0.19, -0.02),
    (-0.15, -0.08),
    (-0.03, -0.10),
    (0.09, -0.08),
    (0.19, -0.02),
    (0.20, 0.14),
    (0.14, 0.30),
    (0.10, 0.43),
    (0.00, 0.45),
)
_THUMB_BASE = ((-0.13, 0.27), (-0.23, 0.15))
_THUMB_OPEN = ((-0.33, 0.03), (-0.41, -0.07))
_FINGERS = (
    ("index", (-0.135, -0.065), (-0.175, -0.435), 0.066),
    ("middle", (-0.025, -0.085), (-0.030, -0.505), 0.068),
    ("ring", (0.075, -0.065), (0.105, -0.445), 0.064),
    ("pinky", (0.160, -0.015), (0.220, -0.315), 0.056),
)


def _lerp(start: Point2, end: Point2, amount: float) -> Point2:
    return (start[0] + (end[0] - start[0]) * amount, start[1] + (end[1] - start[1]) * amount)


def _smooth_closed_polygon(points: tuple[Point2, ...], iterations: int = 3) -> list[Point2]:
    """Subdivide a closed control polygon with Chaikin corner-cutting for smooth curves."""
    pts = list(points)
    for _ in range(iterations):
        refined: list[Point2] = []
        count = len(pts)
        for index in range(count):
            p0 = pts[index]
            p1 = pts[(index + 1) % count]
            refined.append(_lerp(p0, p1, 0.25))
            refined.append(_lerp(p0, p1, 0.75))
        pts = refined
    return pts


def guide_shape(label: str) -> tuple[list[tuple[list[Point2], float, bool]], Point2 | None]:
    """Return finger paths as (points, width, drawn over the palm) and any pinch contact."""
    if label not in POSES:
        raise ValueError(f"Unknown pose label: {label!r}")
    pinch = label.removeprefix("pinch_") if label.startswith("pinch_") else ""
    extended = int(label[-1]) if label.startswith("count_") else (4 if pinch else 0)
    contact = None
    parts: list[tuple[list[Point2], float, bool]] = []
    for index, (name, base, tip, width) in enumerate(_FINGERS):
        if name == pinch:
            contact = (base[0] - 0.03, base[1] - 0.05)
            knuckle = (base[0] + 0.005, base[1] - 0.145)
            parts.append(([base, knuckle, contact], width, True))
        elif index < extended:
            parts.append(
                (
                    [base, _lerp(base, tip, 0.38), _lerp(base, tip, 0.72), tip],
                    width,
                    False,
                )
            )
        else:
            knuckle = (base[0] + 0.004, base[1] - 0.075)
            parts.append(([base, knuckle, (base[0] + 0.008, base[1] + 0.025)], width, True))
    thumb = list(_THUMB_BASE)
    if contact is not None:
        thumb += [_lerp(_THUMB_BASE[1], contact, 0.52), contact]
    elif extended == 5:
        thumb += list(_THUMB_OPEN)
    elif extended == 0:
        thumb = [_THUMB_BASE[0], (-0.17, 0.19), (-0.08, 0.09), (0.03, 0.06)]
    else:
        thumb = [_THUMB_BASE[0], (-0.17, 0.20), (-0.07, 0.13), (0.04, 0.11)]
    parts.append((thumb, 0.078, extended < 5))
    return parts, contact


@lru_cache(maxsize=16)
def _cached_guide_overlay(
    height: int,
    width: int,
    hand: str,
    label: str,
    variant: int,
) -> tuple[
    tuple[int, int, int, int] | None,
    np.ndarray | None,
    np.ndarray | None,
    tuple[int, int, int, int] | None,
]:
    """Precompute the static ROI blend weights and contact marker for a guide variant."""
    ss = 2
    hi_h, hi_w = height * ss, width * ss

    scale = min(hi_w, hi_h) * (0.62, 0.55, 0.67)[variant]
    center = ((0.5, 0.44, 0.56)[variant] * hi_w, hi_h * 0.55)
    angle = radians((0.0, -8.0, 7.0)[variant])
    direction = 1 if hand == "right" else -1
    cos_a, sin_a = cos(angle), sin(angle)

    def pixel(point: Point2) -> tuple[int, int]:
        x, y = point[0] * direction, point[1]
        rotated = (x * cos_a - y * sin_a, x * sin_a + y * cos_a)
        return int(round(center[0] + rotated[0] * scale)), int(
            round(center[1] + rotated[1] * scale)
        )

    def stroke_tapered(
        mask: np.ndarray, points: list[Point2], base_width: float, value: int = 255
    ) -> None:
        steps = 12
        for seg_idx, (start, end) in enumerate(zip(points, points[1:], strict=False)):
            t0 = 1.0 - 0.11 * seg_idx
            t1 = 1.0 - 0.11 * (seg_idx + 1)
            for s in range(steps + 1):
                frac = s / steps
                pt = _lerp(start, end, frac)
                taper = t0 + (t1 - t0) * frac
                radius = max(2, int(round(base_width * taper * scale * 0.5)))
                cv2.circle(mask, pixel(pt), radius, value, -1, cv2.LINE_AA)

    parts, contact = guide_shape(label)
    silhouette = np.zeros((hi_h, hi_w), np.uint8)
    palm_poly = np.array([pixel(p) for p in _smooth_closed_polygon(_PALM_CONTROL)], np.int32)
    cv2.fillPoly(silhouette, [palm_poly], 255, cv2.LINE_AA)

    over_palm_mask = np.zeros((hi_h, hi_w), np.uint8)
    for points, part_width, over_palm in parts:
        stroke_tapered(silhouette, points, part_width)
        if over_palm:
            stroke_tapered(over_palm_mask, points, part_width)

    # Smooth the combined silhouette at 2x resolution so joints blend seamlessly.
    blur = max(5, int(scale * 0.018) | 1)
    silhouette = cv2.GaussianBlur(silhouette, (blur, blur), 0)
    _, silhouette = cv2.threshold(silhouette, 127, 255, cv2.THRESH_BINARY)

    # Compute crisp anti-aliased outer outline and soft inner fold hint.
    outline_thickness = max(2, int(round(scale * 0.007)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (outline_thickness * 2 + 1, outline_thickness * 2 + 1)
    )
    outer_border = cv2.subtract(cv2.dilate(silhouette, kernel), silhouette)
    outer_border = cv2.GaussianBlur(outer_border, (3, 3), 0)

    # Subtle fold highlight for fingers curled over the palm.
    fold_edge = cv2.Canny(over_palm_mask, 80, 180)
    fold_edge = cv2.dilate(fold_edge, np.ones((2, 2), np.uint8))

    # Downsample masks to target resolution with INTER_AREA for crisp anti-aliasing.
    fill_lo = cv2.resize(silhouette, (width, height), interpolation=cv2.INTER_AREA)
    border_lo = cv2.resize(outer_border, (width, height), interpolation=cv2.INTER_AREA)
    fold_lo = cv2.resize(fold_edge, (width, height), interpolation=cv2.INTER_AREA)

    active = (fill_lo > 0) | (border_lo > 0) | (fold_lo > 0)
    ys, xs = np.nonzero(active)
    contact_spec = None
    if contact is not None:
        cx, cy = pixel(contact)
        radius = max(7, int(round(scale * 0.032 / ss)))
        ring_thickness = max(2, int(round(scale * 0.005 / ss)))
        contact_spec = (cx // ss, cy // ss, radius, ring_thickness)

    if ys.size == 0:
        return None, None, None, contact_spec

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    fill_a = (fill_lo[y0:y1, x0:x1].astype(np.float32) / 255.0)[..., None] * 0.24
    fold_a = (fold_lo[y0:y1, x0:x1].astype(np.float32) / 255.0)[..., None] * 0.28
    border_a = (border_lo[y0:y1, x0:x1].astype(np.float32) / 255.0)[..., None] * 0.72

    inv_fold = 1.0 - fold_a
    inv_border = 1.0 - border_a
    keep = (1.0 - fill_a) * inv_fold * inv_border
    guide_rgb = np.array(GUIDE_COLOR, dtype=np.float32)
    outline_rgb = np.array(OUTLINE_COLOR, dtype=np.float32)
    overlay = guide_rgb * (fill_a * inv_fold * inv_border) + outline_rgb * (
        fold_a * inv_border + border_a
    )
    return (y0, y1, x0, x1), keep, overlay, contact_spec


def draw_guide(image: np.ndarray, hand: str, label: str, take_index: int) -> np.ndarray:
    """Draw a smooth, anti-aliased translucent hand silhouette."""
    if hand not in {"left", "right"}:
        raise ValueError(f"Unknown hand: {hand!r}")
    if label not in POSES:
        raise ValueError(f"Unknown pose label: {label!r}")
    height, width = image.shape[:2]
    if height < 1 or width < 1:
        return image.copy()

    bounds, keep, overlay, contact_spec = _cached_guide_overlay(
        height, width, hand, label, take_index % 3
    )
    result = image.copy()
    if bounds is not None and keep is not None and overlay is not None:
        y0, y1, x0, x1 = bounds
        roi = result[y0:y1, x0:x1].astype(np.float32)
        np.clip(roi * keep + overlay, 0, 255, out=roi)
        result[y0:y1, x0:x1] = roi.astype(np.uint8)

    if contact_spec is not None:
        cx_lo, cy_lo, radius, ring_thickness = contact_spec
        cv2.circle(result, (cx_lo, cy_lo), radius, CONTACT_COLOR, ring_thickness, cv2.LINE_AA)
        cv2.circle(result, (cx_lo, cy_lo), max(3, radius // 2), CONTACT_COLOR, -1, cv2.LINE_AA)
    return result
