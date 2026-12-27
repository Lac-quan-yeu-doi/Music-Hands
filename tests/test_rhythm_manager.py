"""Unit and CLI tests for `msh rhythm` preset and pattern management."""

from __future__ import annotations

from pathlib import Path

import pytest

from music_hands.core.rhythm import RHYTHM_PRESETS, load_rhythm_file
from music_hands.tasks.rhythm.manage import (
    create_rhythm_file,
    list_rhythms,
    validate_rhythm_name,
)


def test_validate_rhythm_name_accepts_safe_names() -> None:
    assert validate_rhythm_name("funk_groove-1.0") == "funk_groove-1.0"
    assert validate_rhythm_name("  ballad  ") == "ballad"


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", ".", "..", "a/b", "a\\b", "../escape", "bad name", "name!"],
)
def test_validate_rhythm_name_rejects_unsafe_names(bad_name: str) -> None:
    with pytest.raises(ValueError):
        validate_rhythm_name(bad_name)


def test_create_and_list_rhythm_json_and_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUSIC_HANDS_WORKSPACE_ROOT", str(tmp_path))

    json_path, json_pattern = create_rhythm_file(
        name="custom_json",
        pattern="X . x -",
        bpm=120.0,
        subdivision=2,
        fmt="json",
        workspace_root=tmp_path,
    )
    assert json_path == tmp_path / "artifacts" / "rhythms" / "custom_json.json"
    assert json_path.is_file()
    assert json_pattern.bpm == 120.0

    toml_path, toml_pattern = create_rhythm_file(
        name="custom_toml",
        pattern="X x . x",
        bpm=95.0,
        subdivision=4,
        fmt="toml",
        workspace_root=tmp_path,
    )
    assert toml_path == tmp_path / "artifacts" / "rhythms" / "custom_toml.toml"
    assert toml_path.is_file()
    assert toml_pattern.steps_per_beat == 4

    loaded_json = load_rhythm_file(json_path)
    assert loaded_json.name == "custom_json"
    assert loaded_json.bpm == 120.0

    loaded_toml = load_rhythm_file(toml_path)
    assert loaded_toml.name == "custom_toml"
    assert loaded_toml.steps_per_beat == 4

    summary = list_rhythms(workspace_root=tmp_path)
    preset_names = {item["name"] for item in summary["presets"]}
    assert preset_names == set(RHYTHM_PRESETS)
    saved_names = {item["name"] for item in summary["saved"]}
    assert saved_names == {"custom_json", "custom_toml"}
    assert all(item["valid"] for item in summary["saved"])


def test_create_rhythm_rejects_invalid_bpm_pattern_and_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="BPM"):
        create_rhythm_file(name="too_slow", pattern="X .", bpm=39.0, workspace_root=tmp_path)

    with pytest.raises(ValueError, match="Invalid rhythm step"):
        create_rhythm_file(name="bad_pat", pattern="X Z", bpm=100.0, workspace_root=tmp_path)

    outside = tmp_path.parent / "outside.json"
    with pytest.raises(ValueError, match="escapes workspace"):
        create_rhythm_file(
            name="escape",
            pattern="X .",
            output=outside,
            workspace_root=tmp_path,
        )
