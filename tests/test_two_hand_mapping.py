"""Tests for the two-hand 81-chord formula engine and msh mapping/test CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import music_hands.core.workspace as workspace
from music_hands.cli import main as msh_main
from music_hands.core.chords import (
    ACTIVE_POSES,
    DEFAULT_LEFT_FAMILIES,
    DEFAULT_RIGHT_VARIATIONS,
    DEFAULT_TWO_HAND_MAPPING,
    NO_CHORD,
    VALID_POSES,
    Chord,
    load_two_hand_mapping,
    note_to_semitone,
    resolve_two_hand_chord,
    spell_notes,
    validate_two_hand_mapping_data,
)
from music_hands.tasks.data.guide import POSES as GUIDE_POSES


def _valid_mapping_dict() -> dict[str, object]:
    return {
        "version": "1",
        "left_families": dict(DEFAULT_LEFT_FAMILIES),
        "right_variations": {
            pose: {
                "suffix": var.suffix,
                "label": var.label,
                "offsets": list(var.offsets),
            }
            for pose, var in DEFAULT_RIGHT_VARIATIONS.items()
        },
    }


def test_all_81_combinations_and_semitone_accuracy() -> None:
    combos = DEFAULT_TWO_HAND_MAPPING.all_combinations()
    assert len(combos) == 81

    seen_pairs: set[tuple[str, str]] = set()
    seen_names: set[str] = set()
    for left_pose, right_pose, chord in combos:
        assert left_pose in ACTIVE_POSES
        assert right_pose in ACTIVE_POSES
        seen_pairs.add((left_pose, right_pose))
        seen_names.add(chord.name)

        root = DEFAULT_LEFT_FAMILIES[left_pose]
        variation = DEFAULT_RIGHT_VARIATIONS[right_pose]
        assert len(chord.notes) == len(variation.offsets)

        expected_pcs = [(note_to_semitone(root) + offset) % 12 for offset in variation.offsets]
        actual_pcs = [note_to_semitone(note) for note in chord.notes]
        assert actual_pcs == expected_pcs

    assert len(seen_pairs) == 81
    assert len(seen_names) == 81


@pytest.mark.parametrize(
    ("left_pose", "right_pose", "expected"),
    [
        ("count_1", "pinch_index", Chord("C", ("C", "E", "G"))),
        ("count_5", "pinch_index", Chord("G", ("G", "B", "D"))),
        ("pinch_index", "pinch_middle", Chord("Am", ("A", "C", "E"))),
        ("count_4", "pinch_index", Chord("F", ("F", "A", "C"))),
        ("count_2", "pinch_middle", Chord("Dm", ("D", "F", "A"))),
        ("count_2", "pinch_ring", Chord("D7", ("D", "F#", "A", "C"))),
        ("count_5", "pinch_ring", Chord("G7", ("G", "B", "D", "F"))),
        ("pinch_ring", "count_1", Chord("Bbm7", ("Bb", "Db", "F", "Ab"))),
        ("pinch_pinky", "pinch_middle", Chord("F#m", ("F#", "A", "C#"))),
        ("count_1", "pinch_pinky", Chord("Cadd9", ("C", "E", "G", "D"))),
    ],
)
def test_documented_chord_examples(left_pose: str, right_pose: str, expected: Chord) -> None:
    assert resolve_two_hand_chord(left_pose, right_pose) == expected


@pytest.mark.parametrize(
    ("left_pose", "right_pose"),
    [
        (NO_CHORD, "pinch_index"),
        ("count_1", NO_CHORD),
        (NO_CHORD, NO_CHORD),
        (None, "pinch_index"),
        ("count_1", None),
        (None, None),
    ],
)
def test_neutral_and_missing_poses_produce_silence(
    left_pose: str | None, right_pose: str | None
) -> None:
    assert resolve_two_hand_chord(left_pose, right_pose) is None


def test_unknown_pose_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown left-hand pose"):
        resolve_two_hand_chord("thumbs_up", "pinch_index")
    with pytest.raises(ValueError, match="Unknown right-hand pose"):
        resolve_two_hand_chord("count_1", "thumbs_up")


def test_spell_notes_variable_lengths_and_unicode_accidentals() -> None:
    assert spell_notes("B♭", (0, 3, 7, 10)) == ("Bb", "Db", "F", "Ab")
    assert spell_notes("F♯", (0, 4, 7)) == ("F#", "A#", "C#")
    with pytest.raises(ValueError, match="must not be empty"):
        spell_notes("C", ())


def test_load_custom_json_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", tmp_path)
    data = _valid_mapping_dict()
    assert isinstance(data["left_families"], dict)
    assert isinstance(data["right_variations"], dict)
    data["left_families"]["count_1"] = "C#"
    data["right_variations"]["pinch_index"] = {
        "suffix": "maj7",
        "label": "Major seventh",
        "offsets": [0, 4, 7, 11],
    }

    config_path = tmp_path / "custom_mapping.json"
    config_path.write_text(json.dumps(data), encoding="utf-8")

    mapping = load_two_hand_mapping(config_path)
    assert mapping.resolve("count_1", "pinch_index") == Chord(
        "C#maj7", ("C#", "E#", "G#", "B#")
    ) or (mapping.resolve("count_1", "pinch_index") == Chord("C#maj7", ("C#", "F", "G#", "C")))
    resolved = mapping.resolve("count_1", "pinch_index")
    assert resolved is not None
    assert resolved.name == "C#maj7"
    assert [note_to_semitone(n) for n in resolved.notes] == [1, 5, 8, 0]


def test_load_custom_toml_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", tmp_path)
    lines = ['version = "2"', "", "[left_families]"]
    for pose, root in DEFAULT_LEFT_FAMILIES.items():
        lines.append(f'{pose} = "{root}"')
    lines.append("")
    for pose, var in DEFAULT_RIGHT_VARIATIONS.items():
        lines.append(f"[right_variations.{pose}]")
        lines.append(f'suffix = "{var.suffix}"')
        lines.append(f'label = "{var.label}"')
        offsets_str = ", ".join(str(o) for o in var.offsets)
        lines.append(f"offsets = [{offsets_str}]")
        lines.append("")

    toml_path = tmp_path / "mapping.toml"
    toml_path.write_text("\n".join(lines), encoding="utf-8")

    mapping = load_two_hand_mapping(toml_path)
    assert mapping.version == "2"
    assert mapping.resolve("count_2", "pinch_ring") == Chord("D7", ("D", "F#", "A", "C"))


def test_mapping_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", tmp_path)
    with pytest.raises(ValueError, match="not found"):
        load_two_hand_mapping(tmp_path / "missing.json")

    bad_ext = tmp_path / "mapping.yaml"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported mapping format"):
        load_two_hand_mapping(bad_ext)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse"):
        load_two_hand_mapping(bad_json)

    with pytest.raises(ValueError, match="must be a JSON/TOML object"):
        validate_two_hand_mapping_data(["not", "a", "dict"])

    missing_section = _valid_mapping_dict()
    del missing_section["right_variations"]
    with pytest.raises(ValueError, match="must define both"):
        validate_two_hand_mapping_data(missing_section)

    unknown_top = _valid_mapping_dict()
    unknown_top["extra"] = 123
    with pytest.raises(ValueError, match="Unknown top-level key"):
        validate_two_hand_mapping_data(unknown_top)

    reserved_none = _valid_mapping_dict()
    assert isinstance(reserved_none["left_families"], dict)
    reserved_none["left_families"][NO_CHORD] = "C"
    with pytest.raises(ValueError, match="reserved neutral pose"):
        validate_two_hand_mapping_data(reserved_none)

    missing_pose = _valid_mapping_dict()
    assert isinstance(missing_pose["left_families"], dict)
    del missing_pose["left_families"]["count_1"]
    with pytest.raises(ValueError, match="Missing pose"):
        validate_two_hand_mapping_data(missing_pose)

    bad_note = _valid_mapping_dict()
    assert isinstance(bad_note["left_families"], dict)
    bad_note["left_families"]["count_1"] = "H"
    with pytest.raises(ValueError, match="Invalid note name"):
        validate_two_hand_mapping_data(bad_note)

    bool_offset = _valid_mapping_dict()
    assert isinstance(bool_offset["right_variations"], dict)
    bool_offset["right_variations"]["count_1"]["offsets"] = [True, 3, 7]
    with pytest.raises(ValueError, match="must contain integers"):
        validate_two_hand_mapping_data(bool_offset)

    out_of_range = _valid_mapping_dict()
    assert isinstance(out_of_range["right_variations"], dict)
    out_of_range["right_variations"]["count_1"]["offsets"] = [0, 30]
    with pytest.raises(ValueError, match="between 0 and 24"):
        validate_two_hand_mapping_data(out_of_range)


def test_cli_mapping_show_and_validate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", tmp_path)
    assert msh_main(["mapping", "show"]) == 0
    out = capsys.readouterr().out
    assert "Left-hand families:" in out
    assert "Right-hand variations:" in out
    assert "count_1" in out
    assert "pinch_pinky" in out

    assert msh_main(["mapping", "validate"]) == 0
    assert "81 combinations" in capsys.readouterr().out

    valid_file = tmp_path / "valid.json"
    valid_file.write_text(json.dumps(_valid_mapping_dict()), encoding="utf-8")
    assert msh_main(["mapping", "validate", str(valid_file)]) == 0
    assert "Valid mapping" in capsys.readouterr().out

    invalid_file = tmp_path / "invalid.json"
    invalid_file.write_text('{"left_families": {}}', encoding="utf-8")
    assert msh_main(["mapping", "validate", str(invalid_file)]) == 1
    assert "Invalid mapping" in capsys.readouterr().err

    assert msh_main(["mapping", "show", "--config", str(invalid_file)]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_test_mapping(capsys: pytest.CaptureFixture[str]) -> None:
    assert msh_main(["test", "mapping", "--left", "count_2", "--right", "pinch_ring"]) == 0
    assert "D7 (D, F#, A, C)" in capsys.readouterr().out

    assert msh_main(["test", "mapping", "--left", "none", "--right", "pinch_index"]) == 0
    assert "Silence (none)" in capsys.readouterr().out

    assert msh_main(["test", "mapping", "--all"]) == 0
    out = capsys.readouterr().out
    assert "Verified 81/81 chord combinations." in out

    assert msh_main(["test", "mapping", "--left", "bad_pose", "--right", "count_1"]) == 1
    assert "Error:" in capsys.readouterr().err

    assert msh_main(["test", "mapping"]) == 2
    assert "Error:" in capsys.readouterr().err


def test_workspace_containment_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert workspace.ARTIFACTS == workspace.WORKSPACE_ROOT / "artifacts"

    repo = tmp_path / "code"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", repo)
    monkeypatch.chdir(repo)

    inside = workspace.workspace_output(Path("artifacts/out.json"))
    assert inside == (repo / "artifacts" / "out.json").resolve()

    with pytest.raises(ValueError, match="inside the code workspace"):
        workspace.workspace_output(Path("../outside.json"))

    with pytest.raises(ValueError, match="escapes workspace"):
        workspace.resolve_workspace_path(Path("../outside.json"))

    with pytest.raises(ValueError, match="escapes workspace"):
        workspace.resolve_workspace_path(tmp_path / "outside.json")


def test_cli_rejects_outside_workspace_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "code"
    repo.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_valid_mapping_dict()), encoding="utf-8")

    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", repo)
    monkeypatch.chdir(repo)

    for bad_arg in ("../outside.json", str(outside)):
        assert msh_main(["mapping", "validate", bad_arg]) == 1
        assert "escapes workspace" in capsys.readouterr().err

        assert msh_main(["mapping", "show", "--config", bad_arg]) == 1
        assert "escapes workspace" in capsys.readouterr().err

        assert (
            msh_main(
                [
                    "test",
                    "mapping",
                    "--config",
                    bad_arg,
                    "--left",
                    "pinch_ring",
                    "--right",
                    "pinch_ring",
                ]
            )
            == 1
        )
        assert "escapes workspace" in capsys.readouterr().err


def test_utf8_bom_configs_schema_hardening_and_guide_pose_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", tmp_path)

    # PowerShell 5.1 UTF-8 BOM JSON and TOML files must load cleanly.
    bom_json = tmp_path / "bom_mapping.json"
    bom_json.write_bytes(b"\xef\xbb\xbf" + json.dumps(_valid_mapping_dict()).encode("utf-8"))
    assert load_two_hand_mapping(bom_json).version == "1"

    bom_toml = tmp_path / "bom_mapping.toml"
    toml_lines = ["version = 2", "", "[left_families]"]
    for pose, root in DEFAULT_LEFT_FAMILIES.items():
        toml_lines.append(f'{pose} = "{root}"')
    for pose, var in DEFAULT_RIGHT_VARIATIONS.items():
        toml_lines.append(f"[right_variations.{pose}]")
        toml_lines.append(f'suffix = "{var.suffix}"')
        toml_lines.append(f'label = "{var.label}"')
        toml_lines.append(f"offsets = [{', '.join(str(o) for o in var.offsets)}]")
    bom_toml.write_bytes(b"\xef\xbb\xbf" + "\n".join(toml_lines).encode("utf-8"))
    assert load_two_hand_mapping(bom_toml).version == "2"

    # Reject duplicate offsets, whitespace in suffix, and non-string/int/blank versions.
    dup_offsets = _valid_mapping_dict()
    assert isinstance(dup_offsets["right_variations"], dict)
    dup_offsets["right_variations"]["count_1"]["offsets"] = [0, 3, 3]
    with pytest.raises(ValueError, match="must not contain duplicates"):
        validate_two_hand_mapping_data(dup_offsets)

    ws_suffix = _valid_mapping_dict()
    assert isinstance(ws_suffix["right_variations"], dict)
    ws_suffix["right_variations"]["count_1"]["suffix"] = " m7 "
    with pytest.raises(ValueError, match="without whitespace"):
        validate_two_hand_mapping_data(ws_suffix)

    for bad_ver in (None, True, "", "   ", [1], 0):
        bad_v = _valid_mapping_dict()
        bad_v["version"] = bad_ver
        with pytest.raises(ValueError, match="version"):
            validate_two_hand_mapping_data(bad_v)

    # Reject combining --all with --left or --right in msh test mapping.
    assert msh_main(["test", "mapping", "--all", "--left", "count_1"]) == 2
    assert "cannot combine --all" in capsys.readouterr().err

    # Reject unknown poses even when the opposite hand is neutral or None.
    assert msh_main(["test", "mapping", "--left", "none", "--right", "bogus_pose"]) == 1
    assert "Unknown right-hand pose: 'bogus_pose'" in capsys.readouterr().err
    assert msh_main(["test", "mapping", "--left", "bogus_pose", "--right", "none"]) == 1
    assert "Unknown left-hand pose: 'bogus_pose'" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Unknown right-hand pose"):
        resolve_two_hand_chord(None, "bogus_pose")
    with pytest.raises(ValueError, match="Unknown left-hand pose"):
        resolve_two_hand_chord("bogus_pose", None)

    # Ensure guided collection POSES and DEFAULT_TWO_HAND_MAPPING stay aligned.
    assert tuple(GUIDE_POSES) == VALID_POSES
    spoken_to_note = {"B-flat": "Bb", "F-sharp": "F#"}
    for pose in ACTIVE_POSES:
        _, guide_left, guide_right = GUIDE_POSES[pose]
        expected_root = spoken_to_note.get(guide_left, guide_left)
        assert note_to_semitone(expected_root) == note_to_semitone(DEFAULT_LEFT_FAMILIES[pose])
        assert guide_right == DEFAULT_RIGHT_VARIATIONS[pose].label
