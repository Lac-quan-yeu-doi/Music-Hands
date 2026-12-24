"""Render schematic hand-shape guides in a mirrored capture preview."""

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


def draw_guide(image: np.ndarray, hand: str, label: str, take_index: int) -> np.ndarray:
    """Draw a translucent palm and fingers. Keep this image out of the dataset."""
    height, width = image.shape[:2]
    scale = min(width, height) * (0.85, 0.73, 0.92)[take_index % 3]
    center = ((0.50, 0.44, 0.56)[take_index % 3] * width, height * 0.57)
    palm = [(-0.18, -0.08), (0.17, -0.08), (0.12, 0.24), (-0.12, 0.24)]
    bases = (-0.16, -0.05, 0.06, 0.17)
    tips = ((-0.20, -0.34), (-0.06, -0.43), (0.09, -0.37), (0.23, -0.27))
    fingers = ("index", "middle", "ring", "pinky")
    pinch = label.removeprefix("pinch_") if label.startswith("pinch_") else ""
    extended = int(label[-1]) if label.startswith("count_") else (4 if pinch else 0)
    contact = None
    thumb_tip = (-0.33, -0.04) if extended == 5 else (-0.10, 0.03)
    if pinch:
        index = fingers.index(pinch)
        contact = (bases[index] - 0.05, -0.17)
        thumb_tip = contact
    paths = [[(-0.15, 0.15), (-0.24, 0.04), thumb_tip]]
    for index, (base, tip) in enumerate(zip(bases, tips, strict=True)):
        if contact is not None and fingers[index] == pinch:
            paths.append([(base, -0.08), (base, -0.28), contact])
        elif index < extended:
            paths.append([(base, -0.08), tip])
        else:
            paths.append([(base, -0.08), (base + 0.02, -0.14), (base, -0.01)])

    def pixels(points: list[tuple[float, float]]) -> np.ndarray:
        direction = 1 if hand == "right" else -1
        return np.array(
            [
                (int(center[0] + direction * x * scale), int(center[1] + y * scale))
                for x, y in points
            ],
            dtype=np.int32,
        )

    overlay = image.copy()
    color = (210, 188, 65)
    thickness = max(5, int(scale * 0.072))
    cv2.fillConvexPoly(overlay, pixels(palm), color, cv2.LINE_AA)
    for path in paths:
        points = pixels(path)
        cv2.polylines(overlay, [points], False, color, thickness, cv2.LINE_AA)
        for point in points:
            cv2.circle(overlay, tuple(point), thickness // 2, color, -1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.42, image, 0.58, 0)
