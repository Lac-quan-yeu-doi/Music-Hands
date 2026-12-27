"""Tests for two-hand recognition, independent stabilization, and chord events."""

from types import SimpleNamespace

from music_hands.core.chords import DEFAULT_TWO_HAND_MAPPING
from music_hands.core.events import ChordChanged, ChordReleased
from music_hands.core.two_hand import TwoHandRecognizer

_DUMMY_POINTS = tuple((0.0, 0.0, 0.0) for _ in range(21))
_LEFT_POINTS = tuple((0.1, 0.0, 0.0) for _ in range(21))
_RIGHT_POINTS = tuple((0.2, 0.0, 0.0) for _ in range(21))


class _FakeClassifier:
    def __init__(self, responses: dict[float, tuple[str, float]]) -> None:
        self._responses = responses

    def predict(self, points: tuple[tuple[float, float, float], ...], min_confidence: float):
        label, confidence = self._responses[points[0][0]]
        if confidence < min_confidence:
            return SimpleNamespace(label="none", confidence=confidence)
        return SimpleNamespace(label=label, confidence=confidence)


def test_two_hand_recognizer_emits_chord_changed_and_released() -> None:
    classifier = _FakeClassifier(
        {
            0.1: ("count_1", 0.9),
            0.2: ("count_1", 0.9),
            0.3: ("none", 0.9),
            0.4: ("count_2", 0.4),  # below min_confidence=0.65
        }
    )
    recognizer = TwoHandRecognizer(
        mapping=DEFAULT_TWO_HAND_MAPPING,
        classifier=classifier,  # type: ignore[arg-type]
        min_confidence=0.65,
        stable_ms=100,
    )

    # Initial frame: not yet stabilized
    r1 = recognizer.process_frame(_LEFT_POINTS, _RIGHT_POINTS, timestamp_ms=0)
    assert r1.chord is None
    assert r1.event is None

    # After 120ms: both hands stabilize -> ChordChanged("Cm7", ...)
    r2 = recognizer.process_frame(_LEFT_POINTS, _RIGHT_POINTS, timestamp_ms=120)
    assert r2.left_pose == "count_1"
    assert r2.right_pose == "count_1"
    assert r2.chord is not None
    assert r2.chord.name == "Cm7"
    assert isinstance(r2.event, ChordChanged)
    assert r2.event.chord_name == "Cm7"

    # Same pose held: no duplicate event
    r3 = recognizer.process_frame(_LEFT_POINTS, _RIGHT_POINTS, timestamp_ms=150)
    assert r3.chord is not None
    assert r3.event is None

    # Right hand leaves frame: immediate reset -> ChordReleased("Cm7")
    r4 = recognizer.process_frame(_LEFT_POINTS, (), timestamp_ms=200)
    assert r4.left_pose == "count_1"
    assert r4.right_pose is None
    assert r4.chord is None
    assert isinstance(r4.event, ChordReleased)
    assert r4.event.chord_name == "Cm7"

    # Right hand returns with low confidence -> stays released
    low_conf_points = tuple((0.4, 0.0, 0.0) for _ in range(21))
    r5 = recognizer.process_frame(_LEFT_POINTS, low_conf_points, timestamp_ms=350)
    assert r5.chord is None
    assert r5.event is None

    # Right hand neutral ("none") -> stays released
    none_points = tuple((0.3, 0.0, 0.0) for _ in range(21))
    r6 = recognizer.process_frame(_LEFT_POINTS, none_points, timestamp_ms=500)
    assert r6.chord is None
    assert r6.event is None
