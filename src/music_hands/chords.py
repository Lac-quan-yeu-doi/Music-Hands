"""Map recognized gestures to structured musical chords."""

from dataclasses import dataclass

from music_hands.gestures import Gesture


@dataclass(frozen=True)
class Chord:
    name: str
    notes: tuple[str, str, str]


CHORDS = {
    Gesture.INDEX: Chord("C", ("C", "E", "G")),
    Gesture.MIDDLE: Chord("G", ("G", "B", "D")),
    Gesture.RING: Chord("Am", ("A", "C", "E")),
    Gesture.PINKY: Chord("F", ("F", "A", "C")),
}
NO_CHORD = "none"
GESTURES_BY_LABEL = {chord.name: gesture for gesture, chord in CHORDS.items()}
LABELS = (*GESTURES_BY_LABEL, NO_CHORD)


def chord_for_gesture(gesture: Gesture | None) -> Chord | None:
    return CHORDS[gesture] if gesture is not None else None
