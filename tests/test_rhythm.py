"""Unit tests for custom chord rhythm patterns."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from music_hands.core.rhythm import (
    RHYTHM_PRESETS,
    RhythmStep,
    load_rhythm_file,
    parse_pattern_string,
    resolve_rhythm,
)
from music_hands.core.workspace import workspace_root


def test_parse_pattern_string_spaced_and_compact() -> None:
    spaced = parse_pattern_string("X . x - x . x -", bpm=120, steps_per_beat=2)
    compact = parse_pattern_string("X.x-x.x-", bpm=120, steps_per_beat=2)
    assert spaced.steps == compact.steps
    assert spaced.steps == (
        RhythmStep.ACCENT,
        RhythmStep.REST,
        RhythmStep.HIT,
        RhythmStep.SUSTAIN,
        RhythmStep.HIT,
        RhythmStep.REST,
        RhythmStep.HIT,
        RhythmStep.SUSTAIN,
    )
    assert spaced.bpm == 120.0
    assert spaced.steps_per_beat == 2


@pytest.mark.parametrize(
    ("pattern", "bpm", "spb"),
    [
        ("", 100, 2),
        ("   ", 100, 2),
        ("X . ? .", 100, 2),
        ("X . x .", 39, 2),
        ("X . x .", 241, 2),
        ("X . x .", 100, 0),
    ],
)
def test_parse_pattern_validation_errors(pattern: str, bpm: float, spb: int) -> None:
    with pytest.raises(ValueError):
        parse_pattern_string(pattern, bpm=bpm, steps_per_beat=spb)


@pytest.mark.parametrize("preset_name", list(RHYTHM_PRESETS))
def test_resolve_rhythm_presets(preset_name: str) -> None:
    pattern = resolve_rhythm(preset_name.upper(), bpm=110)
    assert pattern.name == preset_name
    assert pattern.bpm == 110
    assert len(pattern.steps) >= 4


def test_load_rhythm_json_and_toml(tmp_path: Path) -> None:
    # tmp_path under pytest-tmp is inside code/ when run from code/
    rel_dir = tmp_path.relative_to(workspace_root())
    json_path = rel_dir / "pattern.json"
    (workspace_root() / json_path).write_text(
        json.dumps({"pattern": "X - x .", "bpm": 96, "steps_per_beat": 4, "name": "groove"}),
        encoding="utf-8",
    )
    loaded_json = load_rhythm_file(json_path)
    assert loaded_json.name == "groove"
    assert loaded_json.bpm == 96.0
    assert loaded_json.steps_per_beat == 4
    assert loaded_json.steps == (
        RhythmStep.ACCENT,
        RhythmStep.SUSTAIN,
        RhythmStep.HIT,
        RhythmStep.REST,
    )

    toml_path = rel_dir / "pattern.toml"
    (workspace_root() / toml_path).write_text(
        'pattern = "X . x -"\nbpm = 88\nsteps_per_beat = 2\naccent_gain = 1.4\n',
        encoding="utf-8",
    )
    loaded_toml = resolve_rhythm(toml_path.as_posix(), bpm=132)
    assert loaded_toml.bpm == 132.0
    assert loaded_toml.accent_gain == 1.4


def test_load_rhythm_rejects_workspace_escape() -> None:
    with pytest.raises(ValueError, match="escapes workspace"):
        resolve_rhythm("../outside.json")


def test_step_scheduling_deterministic() -> None:
    # 120 BPM, 2 steps/beat -> 4 steps/sec -> 11025 samples/step at 44100 Hz.
    pattern = parse_pattern_string("X . x -", bpm=120, steps_per_beat=2)
    assert pattern.step_duration_samples(44100) == pytest.approx(11025.0)
    assert pattern.step_at_sample(0, 44100) == (0, RhythmStep.ACCENT)
    assert pattern.step_at_sample(11024, 44100) == (0, RhythmStep.ACCENT)
    assert pattern.step_at_sample(11025, 44100) == (1, RhythmStep.REST)
    assert pattern.step_at_sample(22050, 44100) == (2, RhythmStep.HIT)
    assert pattern.step_at_sample(33075, 44100) == (3, RhythmStep.SUSTAIN)
    assert pattern.step_at_sample(44100, 44100) == (4, RhythmStep.ACCENT)


def test_iter_block_segments_splits_boundary() -> None:
    pattern = parse_pattern_string("X . x -", bpm=120, steps_per_beat=2)
    # Boundary between step 0 and step 1 is at sample 11025.
    segments = pattern.iter_block_segments(11000, 50, 44100)
    assert segments == [
        (0, 25, 0, RhythmStep.ACCENT, False),
        (25, 25, 1, RhythmStep.REST, True),
    ]
