"""Render hand-shape guides in a mirrored capture preview."""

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

GUIDE_COLOR = (235, 206, 120)
OUTLINE_COLOR = (255, 244, 214)
CONTACT_COLOR = (120, 220, 255)

Point2 = tuple[float, float]

# A right hand seen palm-first in the mirrored preview, in palm-width units.
# The thumb sits on the screen's left, and the y axis points down.
_PALM = ((-0.13, 0.44), (0.11, 0.44), (0.20, 0.06), (0.18, -0.04), (-0.17, -0.08), (-0.21, 0.16))
_THUMB_BASE = ((-0.12, 0.32), (-0.22, 0.19))
_THUMB_OPEN = ((-0.32, 0.06), (-0.39, -0.04))
_FINGERS = (
    ("index", (-0.13, -0.06), (-0.16, -0.44), 0.074),
    ("middle", (-0.025, -0.08), (-0.03, -0.51), 0.076),
    ("ring", (0.075, -0.06), (0.095, -0.45), 0.072),
    ("pinky", (0.165, -0.01), (0.215, -0.32), 0.064),
)


def _lerp(start: Point2, end: Point2, amount: float) -> Point2:
    return (start[0] + (end[0] - start[0]) * amount, start[1] + (end[1] - start[1]) * amount)


def guide_shape(label: str) -> tuple[list[tuple[list[Point2], float, bool]], Point2 | None]:
    """Return finger paths as (points, width, drawn over the palm) and any pinch contact."""
    pinch = label.removeprefix("pinch_") if label.startswith("pinch_") else ""
    extended = int(label[-1]) if label.startswith("count_") else (4 if pinch else 0)
    contact = None
    parts: list[tuple[list[Point2], float, bool]] = []
    for index, (name, base, tip, width) in enumerate(_FINGERS):
        if name == pinch:
            # The finger bends toward the camera, so it looks short and hooked.
            contact = (base[0] - 0.035, base[1] - 0.06)
            knuckle = (base[0] + 0.005, base[1] - 0.17)
            parts.append(([base, knuckle, contact], width, True))
        elif index < extended:
            parts.append(
                ([base, _lerp(base, tip, 0.45), _lerp(base, tip, 0.75), tip], width, False)
            )
        else:
            # A curled finger shows its knuckle and folds back over the palm.
            knuckle = (base[0] + 0.005, base[1] - 0.085)
            parts.append(([base, knuckle, (base[0] + 0.01, base[1] + 0.03)], width, True))
    thumb = list(_THUMB_BASE)
    if contact is not None:
        thumb += [_lerp(_THUMB_BASE[1], contact, 0.5), contact]
    elif extended == 5:
        thumb += list(_THUMB_OPEN)
    elif extended == 0:
        thumb = [_THUMB_BASE[0], (-0.17, 0.2), (-0.08, 0.09), (0.03, 0.05)]
    else:
        thumb = [_THUMB_BASE[0], (-0.17, 0.21), (-0.07, 0.13), (0.04, 0.10)]
    parts.append((thumb, 0.09, extended < 5))
    return parts, contact


def draw_guide(image: np.ndarray, hand: str, label: str, take_index: int) -> np.ndarray:
    """Draw a translucent hand silhouette. Keep this image out of the dataset."""
    height, width = image.shape[:2]
    variant = take_index % 3
    scale = min(width, height) * (0.64, 0.56, 0.7)[variant]
    center = ((0.5, 0.42, 0.58)[variant] * width, height * 0.54)
    angle = radians((0.0, -10.0, 9.0)[variant])
    direction = 1 if hand == "right" else -1

    def pixel(point: Point2) -> tuple[int, int]:
        x, y = point[0] * direction, point[1]
        rotated = (x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle))
        return int(center[0] + rotated[0] * scale), int(center[1] + rotated[1] * scale)

    def stroke(mask: np.ndarray, points: list[Point2], base_width: float) -> None:
        for index, (start, end) in enumerate(zip(points, points[1:], strict=False)):
            taper = 1 - 0.08 * index
            thickness = max(4, int(base_width * taper * scale))
            cv2.line(mask, pixel(start), pixel(end), 255, thickness, cv2.LINE_AA)
            cv2.circle(mask, pixel(end), thickness // 2, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, pixel(points[0]), max(2, int(base_width * scale) // 2), 255, -1)

    parts, contact = guide_shape(label)
    silhouette = np.zeros((height, width), np.uint8)
    cv2.fillPoly(silhouette, [np.array([pixel(p) for p in _PALM], np.int32)], 255, cv2.LINE_AA)
    front = []
    for points, part_width, over_palm in parts:
        stroke(silhouette, points, part_width)
        if over_palm:
            mask = np.zeros_like(silhouette)
            stroke(mask, points, part_width)
            front.append(mask)
    blur = max(3, int(scale * 0.02) | 1)
    silhouette = cv2.GaussianBlur(silhouette, (blur, blur), 0)
    _, silhouette = cv2.threshold(silhouette, 127, 255, cv2.THRESH_BINARY)

    alpha = silhouette.astype(np.float32)[..., None] / 255 * 0.34
    tint = np.empty_like(image)
    tint[:] = GUIDE_COLOR
    preview = (image * (1 - alpha) + tint * alpha).astype(np.uint8)
    line = max(2, int(scale * 0.006))
    contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(preview, contours, -1, OUTLINE_COLOR, line, cv2.LINE_AA)
    for mask in front:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(preview, contours, -1, OUTLINE_COLOR, max(1, line - 1), cv2.LINE_AA)
    if contact is not None:
        radius = max(6, int(scale * 0.035))
        cv2.circle(preview, pixel(contact), radius, CONTACT_COLOR, line, cv2.LINE_AA)
    return preview
