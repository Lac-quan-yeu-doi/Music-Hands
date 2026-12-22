"""Recognize thumb-to-fingertip pinches from hand landmarks."""

from collections.abc import Sequence
from enum import StrEnum
from math import dist, isfinite
from typing import Generic, TypeVar

Point = tuple[float, float, float]
GestureLabel = TypeVar("GestureLabel", bound=str)


class Gesture(StrEnum):
    INDEX = "Index pinch"
    MIDDLE = "Middle pinch"
    RING = "Ring pinch"
    PINKY = "Pinky pinch"


FINGERTIPS = {
    Gesture.INDEX: 8,
    Gesture.MIDDLE: 12,
    Gesture.RING: 16,
    Gesture.PINKY: 20,
}


def palm_scale(landmarks: Sequence[Point]) -> float | None:
    if len(landmarks) != 21:
        return None
    size = (dist(landmarks[0], landmarks[9]) + dist(landmarks[5], landmarks[17])) / 2
    return size if isfinite(size) and size > 0 else None


def recognize_pinch(landmarks: Sequence[Point], threshold: float = 0.25) -> Gesture | None:
    """Return the single pinched finger, using palm size to normalize distances."""
    palm_size = palm_scale(landmarks)
    if palm_size is None:
        return None

    thumb = landmarks[4]
    distances = {
        gesture: dist(thumb, landmarks[tip]) / palm_size for gesture, tip in FINGERTIPS.items()
    }
    if not all(isfinite(distance) for distance in distances.values()):
        return None

    pinched = [gesture for gesture, distance in distances.items() if distance <= threshold]
    return pinched[0] if len(pinched) == 1 else None


class GestureStabilizer(Generic[GestureLabel]):
    """Require a candidate to persist for a short time before publishing it."""

    def __init__(self, stable_ms: int = 120) -> None:
        if stable_ms < 0:
            raise ValueError("stable_ms must be nonnegative")
        self.stable_ms = stable_ms
        self.active: GestureLabel | None = None
        self._candidate: GestureLabel | None = None
        self._candidate_since = 0

    def update(self, gesture: GestureLabel | None, timestamp_ms: int) -> GestureLabel | None:
        if gesture != self._candidate:
            self._candidate = gesture
            self._candidate_since = timestamp_ms
        if timestamp_ms - self._candidate_since >= self.stable_ms:
            self.active = self._candidate
        return self.active

    def reset(self) -> None:
        """Clear the selection immediately when the hand is lost."""
        self.active = None
        self._candidate = None
        self._candidate_since = 0
