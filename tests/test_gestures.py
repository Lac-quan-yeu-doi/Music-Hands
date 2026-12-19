import pytest

from music_hands.chords import Chord, chord_for_gesture
from music_hands.gestures import FINGERTIPS, Gesture, GestureStabilizer, Point, recognize_pinch


def hand() -> list[Point]:
    landmarks = [(0.0, 0.0, 0.0)] * 21
    landmarks[0] = (0.0, -1.0, 0.0)
    landmarks[9] = (0.0, 0.0, 0.0)
    landmarks[5] = (-0.5, 0.0, 0.0)
    landmarks[17] = (0.5, 0.0, 0.0)
    for index, tip in enumerate(FINGERTIPS.values(), start=1):
        landmarks[tip] = (index * 0.4, 1.0, 0.0)
    return landmarks


@pytest.mark.parametrize(
    ("gesture", "chord"),
    [
        (Gesture.INDEX, Chord("C", ("C", "E", "G"))),
        (Gesture.MIDDLE, Chord("G", ("G", "B", "D"))),
        (Gesture.RING, Chord("Am", ("A", "C", "E"))),
        (Gesture.PINKY, Chord("F", ("F", "A", "C"))),
    ],
)
def test_recognize_and_map_each_gesture(gesture: Gesture, chord: Chord) -> None:
    landmarks = hand()
    landmarks[4] = landmarks[FINGERTIPS[gesture]]
    assert chord_for_gesture(recognize_pinch(landmarks)) == chord


def test_open_hand_has_no_chord() -> None:
    assert chord_for_gesture(recognize_pinch(hand())) is None


def test_ambiguous_pinch_has_no_chord() -> None:
    landmarks = hand()
    landmarks[4] = (0.6, 1.0, 0.0)
    assert recognize_pinch(landmarks) is None


def test_recognition_is_invariant_to_scale_translation_and_mirroring() -> None:
    landmarks = hand()
    landmarks[4] = landmarks[FINGERTIPS[Gesture.RING]]
    transformed = [(-x * 4 + 10, y * 4 - 5, z * 4 + 1) for x, y, z in landmarks]
    assert recognize_pinch(transformed) == Gesture.RING


def test_invalid_landmarks_have_no_gesture() -> None:
    assert recognize_pinch([]) is None
    assert recognize_pinch([(0.0, 0.0, 0.0)] * 21) is None


def test_stabilizer_filters_transitions_and_clears_after_release() -> None:
    stabilizer = GestureStabilizer(stable_ms=120)
    assert stabilizer.update(Gesture.INDEX, 0) is None
    assert stabilizer.update(Gesture.INDEX, 119) is None
    assert stabilizer.update(Gesture.INDEX, 120) == Gesture.INDEX
    assert stabilizer.update(Gesture.MIDDLE, 140) == Gesture.INDEX
    assert stabilizer.update(Gesture.RING, 160) == Gesture.INDEX
    assert stabilizer.update(Gesture.RING, 280) == Gesture.RING
    assert stabilizer.update(None, 300) == Gesture.RING
    assert stabilizer.update(None, 420) is None


def test_stabilizer_resets_on_tracking_loss() -> None:
    stabilizer = GestureStabilizer(stable_ms=100)
    stabilizer.update(Gesture.INDEX, 0)
    assert stabilizer.update(Gesture.INDEX, 100) == Gesture.INDEX
    stabilizer.reset()
    assert stabilizer.active is None
    assert stabilizer.update(Gesture.INDEX, 101) is None


def test_zero_stability_duration() -> None:
    stabilizer = GestureStabilizer(stable_ms=0)
    assert stabilizer.update(Gesture.PINKY, 0) == Gesture.PINKY
    assert stabilizer.update(None, 1) is None
