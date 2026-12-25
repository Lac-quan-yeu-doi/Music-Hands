"""Map recognized gestures to structured musical chords."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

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
DEFAULT_MAPPING = {chord.name: chord for chord in CHORDS.values()}


def chord_for_gesture(gesture: Gesture | None) -> Chord | None:
    return CHORDS[gesture] if gesture is not None else None


def load_mapping(path: Path, labels: Sequence[str]) -> dict[str, Chord]:
    """Load the selected musical assignments for a trained set of gestures."""
    try:
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, dict):
            raise ValueError("Expected a JSON object")
        mapping = {}
        for label, entry in entries.items():
            if label == NO_CHORD or label not in labels:
                raise ValueError(f"Unknown or reserved gesture: {label}")
            if isinstance(entry, str):
                if entry not in DEFAULT_MAPPING:
                    presets = ", ".join(DEFAULT_MAPPING)
                    raise ValueError(
                        f"Unknown preset chord {entry!r} for {label}; "
                        f"use one of ({presets}) or a {{'name', 'notes'}} object"
                    )
                mapping[label] = DEFAULT_MAPPING[entry]
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"Expected a chord name or {{'name', 'notes'}} object for {label}")
            name, notes = entry["name"], entry["notes"]
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(notes, list)
                or len(notes) != 3
                or any(not isinstance(note, str) or not note.strip() for note in notes)
            ):
                raise ValueError(f"Expected a chord name and three notes for {label}")
            mapping[label] = Chord(name, tuple(notes))
        return mapping
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError(f"Invalid chord mapping {path}: {error}") from error
