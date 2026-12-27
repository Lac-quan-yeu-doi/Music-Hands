"""Tests for two-hand camera landmark extraction."""

from types import SimpleNamespace

import numpy as np

from music_hands.camera import TwoHandFrame, _two_hand_frames


def _landmark(x: float, y: float, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


def _hand_landmarks(offset: float) -> list[SimpleNamespace]:
    return [_landmark(0.1 + offset, 0.2 + i * 0.01, 0.01 * i) for i in range(21)]


class _FakeCamera:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = iter(frames)

    def read(self) -> tuple[bool, np.ndarray]:
        try:
            return True, next(self._frames)
        except StopIteration:
            return False, np.empty((0, 0, 3), dtype=np.uint8)


class _FakeLandmarker:
    def __init__(self, results: list[SimpleNamespace]) -> None:
        self._results = iter(results)

    def detect_for_video(self, _image: object, _timestamp: int) -> SimpleNamespace:
        return next(self._results)


def test_two_hand_frames_extracts_left_and_right_hands() -> None:
    raw = np.zeros((48, 64, 3), dtype=np.uint8)
    result_two = SimpleNamespace(
        hand_world_landmarks=[_hand_landmarks(0.0), _hand_landmarks(0.5)],
        hand_landmarks=[_hand_landmarks(0.1), _hand_landmarks(0.6)],
        handedness=[
            [SimpleNamespace(category_name="Left")],
            [SimpleNamespace(category_name="Right")],
        ],
    )
    result_one = SimpleNamespace(
        hand_world_landmarks=[_hand_landmarks(0.2)],
        hand_landmarks=[_hand_landmarks(0.3)],
        handedness=[[SimpleNamespace(category_name="Right")]],
    )
    result_zero = SimpleNamespace(
        hand_world_landmarks=[],
        hand_landmarks=[],
        handedness=[],
    )

    frames = _two_hand_frames(
        _FakeCamera([raw, raw, raw]),  # type: ignore[arg-type]
        _FakeLandmarker([result_two, result_one, result_zero]),  # type: ignore[arg-type]
        annotate=False,
    )

    first = next(frames)
    assert isinstance(first, TwoHandFrame)
    assert first.hand_count == 2
    assert len(first.left_points) == 21
    assert len(first.right_points) == 21
    assert first.left_points[0][0] == 0.1
    assert first.right_points[0][0] == 0.6
    assert len(first.left_image_points) == 21
    assert len(first.right_image_points) == 21

    second = next(frames)
    assert second.hand_count == 1
    assert second.left_points == ()
    assert len(second.right_points) == 21

    third = next(frames)
    assert third.hand_count == 0
    assert third.left_points == ()
    assert third.right_points == ()
