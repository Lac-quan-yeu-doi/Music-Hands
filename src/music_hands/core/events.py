"""Musical event models and note/frequency conversion helpers."""

from collections.abc import Sequence
from dataclasses import dataclass

_PITCH_CLASSES: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}


def note_name_to_midi(note: str, default_octave: int = 4) -> int:
    """Convert a note name (e.g. ``'C'``, ``'F#3'``, ``'Bb4'``) to a MIDI note number."""
    cleaned = note.strip()
    if not cleaned:
        raise ValueError("Note name cannot be empty")
    idx = 1
    if len(cleaned) > 1 and cleaned[1] in ("#", "b", "B"):
        idx = 2
    pitch_token = cleaned[:idx].upper()
    octave_token = cleaned[idx:]
    if pitch_token not in _PITCH_CLASSES:
        raise ValueError(f"Unknown note name: {note!r}")
    if octave_token:
        try:
            octave = int(octave_token)
        except ValueError as error:
            raise ValueError(f"Invalid octave in note name: {note!r}") from error
    else:
        octave = default_octave
    midi_note = (octave + 1) * 12 + _PITCH_CLASSES[pitch_token]
    if not 0 <= midi_note <= 127:
        raise ValueError(f"MIDI note out of range [0, 127]: {midi_note} for {note!r}")
    return midi_note


def chord_to_midi_notes(notes: Sequence[str], default_octave: int = 4) -> tuple[int, ...]:
    """Convert a sequence of note names to MIDI note numbers."""
    return tuple(note_name_to_midi(note, default_octave=default_octave) for note in notes)


def midi_to_freq(midi_note: int) -> float:
    """Return the equal-temperament frequency in Hz for a MIDI note number."""
    if not 0 <= midi_note <= 127:
        raise ValueError(f"MIDI note out of range [0, 127]: {midi_note}")
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


@dataclass(frozen=True)
class NoteOn:
    """Trigger a single MIDI note."""

    midi_note: int
    velocity: int = 100
    channel: int = 0
    timestamp_ms: int = 0


@dataclass(frozen=True)
class NoteOff:
    """Release a single MIDI note."""

    midi_note: int
    velocity: int = 0
    channel: int = 0
    timestamp_ms: int = 0


@dataclass(frozen=True)
class ChordChanged:
    """Transition to a new active chord."""

    chord_name: str
    notes: tuple[str, ...]
    midi_notes: tuple[int, ...]
    velocity: int = 100
    channel: int = 0
    timestamp_ms: int = 0


@dataclass(frozen=True)
class ChordReleased:
    """Release the active chord (neutral pose, tracking loss, or shutdown)."""

    chord_name: str | None = None
    midi_notes: tuple[int, ...] = ()
    channel: int = 0
    timestamp_ms: int = 0


MusicalEvent = NoteOn | NoteOff | ChordChanged | ChordReleased
