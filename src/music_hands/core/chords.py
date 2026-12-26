"""Two-hand chord formula mapping and configuration validation."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from music_hands.core.workspace import resolve_workspace_path

NO_CHORD = "none"

ACTIVE_POSES: tuple[str, ...] = (
    "count_1",
    "count_2",
    "count_3",
    "count_4",
    "count_5",
    "pinch_index",
    "pinch_middle",
    "pinch_ring",
    "pinch_pinky",
)
VALID_POSES: tuple[str, ...] = (*ACTIVE_POSES, NO_CHORD)

_LETTERS = ("C", "D", "E", "F", "G", "A", "B")
_LETTER_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_NOTES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_DIATONIC_STEPS = {
    0: 0,
    1: 1,
    2: 1,
    3: 2,
    4: 2,
    5: 3,
    6: 4,
    7: 4,
    8: 4,
    9: 5,
    10: 6,
    11: 6,
}
_ENHARMONIC_FALLBACKS = {"B#", "E#", "Cb", "Fb"}
_FLAT_ROOTS = {"F", "Bb", "Eb", "Ab", "Db", "Gb"}


@dataclass(frozen=True)
class Chord:
    """Resolved musical chord with its display name and ordered note tuple."""

    name: str
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ChordVariation:
    """Chord quality formula defined by a suffix, human label, and semitone offsets."""

    suffix: str
    label: str
    offsets: tuple[int, ...]


@dataclass(frozen=True)
class TwoHandMapping:
    """Two-hand chord mapping from left-hand families and right-hand variations."""

    left_families: dict[str, str]
    right_variations: dict[str, ChordVariation]
    neutral_pose: str = NO_CHORD
    version: str = "1"

    def resolve(self, left_pose: str | None, right_pose: str | None) -> Chord | None:
        """Resolve a left/right pose pair to a Chord, or None for silence."""
        if (
            left_pose is not None
            and left_pose != self.neutral_pose
            and left_pose not in self.left_families
        ):
            raise ValueError(f"Unknown left-hand pose: {left_pose!r}")
        if (
            right_pose is not None
            and right_pose != self.neutral_pose
            and right_pose not in self.right_variations
        ):
            raise ValueError(f"Unknown right-hand pose: {right_pose!r}")
        if (
            left_pose is None
            or right_pose is None
            or left_pose == self.neutral_pose
            or right_pose == self.neutral_pose
        ):
            return None

        root = self.left_families[left_pose]
        variation = self.right_variations[right_pose]
        notes = spell_notes(root, variation.offsets)
        return Chord(name=f"{root}{variation.suffix}", notes=notes)

    def all_combinations(self) -> list[tuple[str, str, Chord]]:
        """Return all active (left_pose, right_pose, Chord) combinations in canonical order."""
        combinations: list[tuple[str, str, Chord]] = []
        for left_pose in self.left_families:
            for right_pose in self.right_variations:
                chord = self.resolve(left_pose, right_pose)
                if chord is not None:
                    combinations.append((left_pose, right_pose, chord))
        return combinations


DEFAULT_LEFT_FAMILIES: dict[str, str] = {
    "count_1": "C",
    "count_2": "D",
    "count_3": "E",
    "count_4": "F",
    "count_5": "G",
    "pinch_index": "A",
    "pinch_middle": "B",
    "pinch_ring": "Bb",
    "pinch_pinky": "F#",
}

DEFAULT_RIGHT_VARIATIONS: dict[str, ChordVariation] = {
    "count_1": ChordVariation(suffix="m7", label="Minor seventh", offsets=(0, 3, 7, 10)),
    "count_2": ChordVariation(suffix="sus2", label="Suspended second", offsets=(0, 2, 7)),
    "count_3": ChordVariation(suffix="sus4", label="Suspended fourth", offsets=(0, 5, 7)),
    "count_4": ChordVariation(suffix="dim", label="Diminished", offsets=(0, 3, 6)),
    "count_5": ChordVariation(suffix="aug", label="Augmented", offsets=(0, 4, 8)),
    "pinch_index": ChordVariation(suffix="", label="Major", offsets=(0, 4, 7)),
    "pinch_middle": ChordVariation(suffix="m", label="Minor", offsets=(0, 3, 7)),
    "pinch_ring": ChordVariation(suffix="7", label="Dominant seventh", offsets=(0, 4, 7, 10)),
    "pinch_pinky": ChordVariation(suffix="add9", label="Added ninth", offsets=(0, 4, 7, 14)),
}

DEFAULT_TWO_HAND_MAPPING = TwoHandMapping(
    left_families=dict(DEFAULT_LEFT_FAMILIES),
    right_variations=dict(DEFAULT_RIGHT_VARIATIONS),
)


def normalize_note(note: str) -> str:
    """Normalize a pitch name (e.g. B♭ -> Bb, F♯ -> F#) and validate it."""
    if not isinstance(note, str):
        raise ValueError(f"Note must be a string, got {type(note).__name__}")
    cleaned = note.strip().replace("♭", "b").replace("♯", "#")
    if len(cleaned) not in (1, 2):
        raise ValueError(f"Invalid note name: {note!r}")
    letter = cleaned[0].upper()
    accidental = cleaned[1:] if len(cleaned) == 2 else ""
    if letter not in _LETTER_SEMITONES or accidental not in ("", "#", "b"):
        raise ValueError(f"Invalid note name: {note!r}")
    return f"{letter}{accidental}"


def note_to_semitone(note: str) -> int:
    """Convert a normalized pitch name to a chromatic semitone in [0, 11]."""
    normalized = normalize_note(note)
    base = _LETTER_SEMITONES[normalized[0]]
    accidental = normalized[1:]
    if accidental == "#":
        return (base + 1) % 12
    if accidental == "b":
        return (base - 1) % 12
    return base


def _spell_interval(root: str, offset: int) -> str:
    root_norm = normalize_note(root)
    root_letter_idx = _LETTERS.index(root_norm[0])
    root_pc = note_to_semitone(root_norm)
    target_pc = (root_pc + offset) % 12

    step = _DIATONIC_STEPS[offset % 12]
    target_letter = _LETTERS[(root_letter_idx + step) % len(_LETTERS)]
    natural_pc = _LETTER_SEMITONES[target_letter]
    diff = (target_pc - natural_pc) % 12
    if diff == 0:
        candidate = target_letter
    elif diff == 1:
        candidate = f"{target_letter}#"
    elif diff == 11:
        candidate = f"{target_letter}b"
    else:
        candidate = ""

    if candidate and candidate not in _ENHARMONIC_FALLBACKS:
        return candidate

    palette = _FLAT_NOTES if (root_norm in _FLAT_ROOTS or root_norm.endswith("b")) else _SHARP_NOTES
    return palette[target_pc]


def spell_notes(root: str, offsets: Sequence[int]) -> tuple[str, ...]:
    """Compute a variable-length tuple of note names from a root and semitone offsets."""
    normalized_root = normalize_note(root)
    if not offsets:
        raise ValueError("Chord offsets must not be empty")
    return tuple(_spell_interval(normalized_root, offset) for offset in offsets)


def resolve_two_hand_chord(
    left_pose: str | None,
    right_pose: str | None,
    mapping: TwoHandMapping = DEFAULT_TWO_HAND_MAPPING,
) -> Chord | None:
    """Resolve a pair of left/right poses using the provided two-hand mapping."""
    return mapping.resolve(left_pose, right_pose)


def _validate_pose_keys(section: dict[str, Any], section_name: str) -> None:
    keys = set(section.keys())
    if NO_CHORD in keys:
        raise ValueError(f"{section_name} must not assign reserved neutral pose {NO_CHORD!r}")
    unknown = sorted(keys - set(ACTIVE_POSES))
    if unknown:
        raise ValueError(f"Unknown pose(s) in {section_name}: {', '.join(unknown)}")
    missing = sorted(set(ACTIVE_POSES) - keys)
    if missing:
        raise ValueError(f"Missing pose(s) in {section_name}: {', '.join(missing)}")


def validate_two_hand_mapping_data(data: object) -> TwoHandMapping:
    """Validate parsed JSON/TOML mapping data and return a TwoHandMapping."""
    if not isinstance(data, dict):
        raise ValueError("Mapping configuration must be a JSON/TOML object")

    allowed_top_keys = {"version", "neutral", "left_families", "right_variations"}
    unknown_top = sorted(set(data.keys()) - allowed_top_keys)
    if unknown_top:
        raise ValueError(f"Unknown top-level key(s): {', '.join(unknown_top)}")

    if "left_families" not in data or "right_variations" not in data:
        raise ValueError("Mapping must define both 'left_families' and 'right_variations'")

    raw_left = data["left_families"]
    raw_right = data["right_variations"]
    if not isinstance(raw_left, dict) or not isinstance(raw_right, dict):
        raise ValueError("'left_families' and 'right_variations' must be objects/tables")

    _validate_pose_keys(raw_left, "left_families")
    _validate_pose_keys(raw_right, "right_variations")

    left_families: dict[str, str] = {}
    for pose in ACTIVE_POSES:
        left_families[pose] = normalize_note(raw_left[pose])

    right_variations: dict[str, ChordVariation] = {}
    for pose in ACTIVE_POSES:
        entry = raw_right[pose]
        if not isinstance(entry, dict):
            raise ValueError(f"right_variations[{pose!r}] must be an object/table")
        allowed_var_keys = {"suffix", "label", "offsets"}
        unknown_var = sorted(set(entry.keys()) - allowed_var_keys)
        if unknown_var:
            raise ValueError(
                f"Unknown key(s) in right_variations[{pose!r}]: {', '.join(unknown_var)}"
            )
        if "suffix" not in entry or "offsets" not in entry:
            raise ValueError(f"right_variations[{pose!r}] must define 'suffix' and 'offsets'")

        suffix = entry["suffix"]
        if not isinstance(suffix, str) or any(ch.isspace() for ch in suffix):
            raise ValueError(
                f"right_variations[{pose!r}].suffix must be a string without whitespace"
            )

        label = entry.get("label", suffix or "Major")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"right_variations[{pose!r}].label must be a non-empty string")

        raw_offsets = entry["offsets"]
        if not isinstance(raw_offsets, list) or not raw_offsets:
            raise ValueError(f"right_variations[{pose!r}].offsets must be a non-empty list")
        offsets: list[int] = []
        for offset in raw_offsets:
            if isinstance(offset, bool) or not isinstance(offset, int):
                raise ValueError(
                    f"right_variations[{pose!r}].offsets must contain integers, got {offset!r}"
                )
            if offset < 0 or offset > 24:
                raise ValueError(
                    f"right_variations[{pose!r}].offsets values must be between 0 and 24"
                )
            offsets.append(offset)
        if len(set(offsets)) != len(offsets):
            raise ValueError(f"right_variations[{pose!r}].offsets must not contain duplicates")

        right_variations[pose] = ChordVariation(
            suffix=suffix,
            label=label.strip(),
            offsets=tuple(offsets),
        )

    neutral = data.get("neutral", NO_CHORD)
    if neutral != NO_CHORD:
        raise ValueError(f"neutral pose must be {NO_CHORD!r}, got {neutral!r}")

    raw_version = data.get("version", "1")
    if isinstance(raw_version, bool) or not isinstance(raw_version, (str, int)):
        raise ValueError("version must be a non-empty string or integer")
    if isinstance(raw_version, int) and raw_version < 1:
        raise ValueError("version integer must be positive")
    version = str(raw_version).strip()
    if not version:
        raise ValueError("version must be a non-empty string")
    return TwoHandMapping(
        left_families=left_families,
        right_variations=right_variations,
        neutral_pose=neutral,
        version=version,
    )


def load_two_hand_mapping(path: Path) -> TwoHandMapping:
    """Load and validate a two-hand chord mapping from a JSON or TOML file."""
    resolved_path = resolve_workspace_path(path)
    if not resolved_path.exists():
        raise ValueError(f"Mapping file not found: {path}")
    if not resolved_path.is_file():
        raise ValueError(f"Mapping path is not a file: {path}")

    suffix = resolved_path.suffix.lower()
    try:
        raw_text = resolved_path.read_text(encoding="utf-8-sig")
        if suffix == ".toml":
            data = tomllib.loads(raw_text)
        elif suffix == ".json":
            data = json.loads(raw_text)
        else:
            raise ValueError(f"Unsupported mapping format {suffix!r}; expected .json or .toml")
    except (OSError, json.JSONDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"Failed to parse mapping file {path}: {error}") from error

    return validate_two_hand_mapping_data(data)
