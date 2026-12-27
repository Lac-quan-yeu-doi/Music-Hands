"""Two-hand gesture recognition, independent stabilization, and chord event emission."""

from __future__ import annotations

from dataclasses import dataclass

from music_hands.chords import NO_CHORD
from music_hands.classifier import ChordClassifier
from music_hands.core.chords import DEFAULT_TWO_HAND_MAPPING, Chord, TwoHandMapping
from music_hands.core.events import ChordChanged, ChordReleased, chord_to_midi_notes
from music_hands.gestures import Gesture, GestureStabilizer, Point, recognize_pinch

_PINCH_TO_POSE: dict[Gesture, str] = {
    Gesture.INDEX: "pinch_index",
    Gesture.MIDDLE: "pinch_middle",
    Gesture.RING: "pinch_ring",
    Gesture.PINKY: "pinch_pinky",
}


@dataclass(frozen=True)
class TwoHandResult:
    """Per-frame output from two-hand recognition and stabilization."""

    left_pose: str | None
    right_pose: str | None
    chord: Chord | None
    event: ChordChanged | ChordReleased | None


class TwoHandRecognizer:
    """Recognize left/right hand poses independently and resolve two-hand chords."""

    def __init__(
        self,
        *,
        mapping: TwoHandMapping = DEFAULT_TWO_HAND_MAPPING,
        classifier: ChordClassifier | None = None,
        min_confidence: float = 0.65,
        pinch_threshold: float = 0.25,
        stable_ms: int = 120,
    ) -> None:
        self._mapping = mapping
        self._classifier = classifier
        self._min_confidence = min_confidence
        self._pinch_threshold = pinch_threshold
        self._left_stabilizer = GestureStabilizer[str](stable_ms)
        self._right_stabilizer = GestureStabilizer[str](stable_ms)
        self._active_chord: Chord | None = None

    def _classify_hand(
        self,
        points: tuple[Point, ...],
        stabilizer: GestureStabilizer[str],
        timestamp_ms: int,
    ) -> str | None:
        if not points:
            stabilizer.reset()
            return None
        if self._classifier is not None:
            prediction = self._classifier.predict(points, self._min_confidence)
            candidate = prediction.label if prediction.label != NO_CHORD else None
        else:
            gesture = recognize_pinch(points, self._pinch_threshold)
            candidate = _PINCH_TO_POSE[gesture] if gesture else None
        return stabilizer.update(candidate, timestamp_ms)

    def process_frame(
        self,
        left_points: tuple[Point, ...],
        right_points: tuple[Point, ...],
        timestamp_ms: int,
    ) -> TwoHandResult:
        """Process one frame of left/right hand landmarks and emit chord events."""
        left_pose = self._classify_hand(left_points, self._left_stabilizer, timestamp_ms)
        right_pose = self._classify_hand(right_points, self._right_stabilizer, timestamp_ms)
        chord = self._mapping.resolve(left_pose, right_pose)

        event: ChordChanged | ChordReleased | None = None
        if chord is not None:
            if self._active_chord is None or chord != self._active_chord:
                event = ChordChanged(
                    chord_name=chord.name,
                    notes=chord.notes,
                    midi_notes=chord_to_midi_notes(chord.notes),
                    timestamp_ms=timestamp_ms,
                )
                self._active_chord = chord
        elif self._active_chord is not None:
            event = ChordReleased(chord_name=self._active_chord.name)
            self._active_chord = None

        return TwoHandResult(
            left_pose=left_pose,
            right_pose=right_pose,
            chord=chord,
            event=event,
        )
