"""Tests for workspace containment and `msh data validate` / `msh data preprocess`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from music_hands import cli
from music_hands.chords import GESTURES_BY_LABEL, LABELS
from music_hands.classifier import FEATURE_VERSION, extract_features
from music_hands.core import workspace
from music_hands.dataset import append_take
from music_hands.gestures import FINGERTIPS, Point
from music_hands.tasks.data.preprocess import preprocess_dataset
from music_hands.tasks.data.validate import validate_dataset


def _pose(label: str, offset: float = 0.0) -> tuple[Point, ...]:
    points = [(0.0, 0.0, 0.0)] * 21
    points[0] = (0.0, -1.0, 0.0)
    points[9] = (0.0, 0.0, 0.0)
    points[5] = (-0.5, 0.0, 0.0)
    points[17] = (0.5, 0.0, 0.0)
    for index, tip in enumerate(FINGERTIPS.values(), start=1):
        points[tip] = (index * 0.4, 1.0, 0.0)
    gesture = GESTURES_BY_LABEL.get(label)
    if gesture is not None:
        x, y, z = points[FINGERTIPS[gesture]]
        points[4] = (x + offset, y, z)
    else:
        points[4] = (-1.0 + offset, 0.0, 0.0)
    return tuple(points)


def _write_jsonl_dataset(
    path: Path,
    labels: tuple[str, ...] = LABELS,
    takes_per_label: int = 3,
    frames_per_take: int = 2,
) -> Path:
    for label in labels:
        for take_idx in range(takes_per_label):
            frames = [
                _pose(label, offset=take_idx * 0.02 + frame_idx * 0.002)
                for frame_idx in range(frames_per_take)
            ]
            append_take(path, label, f"{label}-take-{take_idx}", frames, labels=labels)
    return path


def _write_image_sample_dataset(
    root: Path,
    *,
    gestures: tuple[str, ...] = ("count_1", "count_2", "none"),
    takes_per_gesture: int = 2,
    missing_image: bool = False,
) -> Path:
    for gesture in gestures:
        for hand in ("left", "right"):
            for take_idx in range(takes_per_gesture):
                take_id = f"{hand}-{gesture}-take-{take_idx:03d}"
                take_dir = root / f"take-{take_id}"
                take_dir.mkdir(parents=True, exist_ok=True)
                rows: list[str] = []
                for frame_idx in range(2):
                    img_name = f"frame_{frame_idx:03d}.png"
                    if not (missing_image and frame_idx == 0 and take_idx == 0):
                        (take_dir / img_name).write_bytes(b"\x89PNG\r\n\x1a\nfake")
                    row = {
                        "schema_version": "1.0",
                        "session_id": "sess-001",
                        "take_id": take_id,
                        "frame_index": frame_idx,
                        "timestamp_ms": frame_idx * 100,
                        "hand": hand,
                        "gesture": gesture,
                        "image": img_name,
                        "landmarks": [list(pt) for pt in _pose("C", offset=take_idx * 0.01)],
                    }
                    rows.append(json.dumps(row))
                (take_dir / "samples.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def test_workspace_containment_and_defaults(tmp_path: Path) -> None:
    root = tmp_path / "code"
    root.mkdir()

    resolved = workspace.resolve_workspace_path("artifacts/out.json", root=root)
    assert resolved == (root / "artifacts" / "out.json").resolve()

    default_out = workspace.resolve_output_path(None, "processed/data.json", root=root)
    assert default_out == (root / "artifacts" / "processed" / "data.json").resolve()

    with pytest.raises(ValueError, match="escapes workspace root"):
        workspace.resolve_workspace_path("../outside.json", root=root)

    outside_abs = tmp_path / "outside.json"
    with pytest.raises(ValueError, match="escapes workspace root"):
        workspace.resolve_output_path(outside_abs, "processed/data.json", root=root)


def test_validate_jsonl_dataset_success_and_warnings(tmp_path: Path) -> None:
    dataset = _write_jsonl_dataset(tmp_path / "samples.jsonl", labels=("C", "G"), takes_per_label=1)
    report, records = validate_dataset(dataset, min_takes_per_label=2)

    assert report.valid is True
    assert report.dataset_format == "jsonl"
    assert report.total_records == 4
    assert report.valid_records == 4
    assert len(records) == 4
    assert any("at least 2 required" in w for w in report.warnings)
    assert any("Neutral 'none' class is missing" in w for w in report.warnings)


def test_validate_image_sample_dataset_and_missing_image(tmp_path: Path) -> None:
    valid_dir = _write_image_sample_dataset(tmp_path / "valid_imgs")
    report, _ = validate_dataset(valid_dir)
    assert report.valid is True
    assert report.dataset_format == "image-samples"
    assert report.hand_counts == {"left": 12, "right": 12}

    broken_dir = _write_image_sample_dataset(tmp_path / "broken_imgs", missing_image=True)
    broken_report, _ = validate_dataset(broken_dir)
    assert broken_report.valid is False
    assert any("referenced image file missing" in err for err in broken_report.errors)


def test_validate_detects_bad_landmarks_and_mixed_take_labels(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.jsonl"
    bad_rows = [
        "{not-json",
        json.dumps({"label": "C", "take": "t1", "landmarks": [[0.0, 0.0, 0.0]] * 5}),
        json.dumps({"label": "C", "take": "shared", "landmarks": [list(p) for p in _pose("C")]}),
        json.dumps({"label": "G", "take": "shared", "landmarks": [list(p) for p in _pose("G")]}),
    ]
    bad_path.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")

    report, _ = validate_dataset(bad_path)
    assert report.valid is False
    assert report.total_records == 4
    assert report.valid_records == 2
    assert any("invalid JSON" in err for err in report.errors)
    assert any("21 valid 3D coordinates" in err for err in report.errors)
    assert any("contains multiple labels" in err for err in report.errors)


def test_cli_validate_json_report_and_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", fake_root)

    dataset = _write_jsonl_dataset(fake_root / "samples.jsonl")
    exit_code = cli.main(
        [
            "data",
            "validate",
            str(dataset),
            "--json",
            "--report",
            "artifacts/reports/val.json",
        ]
    )
    assert exit_code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["valid"] is True
    assert (fake_root / "artifacts" / "reports" / "val.json").is_file()

    escape_code = cli.main(["data", "validate", str(dataset), "--report", "../outside.json"])
    assert escape_code == 1


def test_preprocess_extracts_210_features_and_splits_disjoint_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", fake_root)

    dataset = _write_jsonl_dataset(
        fake_root / "samples.jsonl", takes_per_label=4, frames_per_take=3
    )
    exit_code = cli.main(["data", "preprocess", str(dataset), "--seed", "7"])
    assert exit_code == 0

    output_file = fake_root / "artifacts" / "processed" / "dataset.json"
    assert output_file.is_file()
    payload = json.loads(output_file.read_text(encoding="utf-8"))

    assert payload["feature_version"] == FEATURE_VERSION
    assert payload["num_features"] == 210
    assert set(payload["train_takes"]).isdisjoint(payload["val_takes"])
    assert payload["summary"]["train_samples"] + payload["summary"]["val_samples"] == 60

    first_row = payload["train"][0]
    assert len(first_row["features"]) == 210

    expected_features = extract_features(_pose("C", offset=0.0))
    assert expected_features is not None
    c_zero = [r for r in payload["train"] + payload["val"] if r["take"] == "C-take-0"][0]
    assert np.allclose(c_zero["features"], expected_features)


def test_preprocess_image_samples_jsonl_output_and_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", fake_root)

    img_dir = _write_image_sample_dataset(fake_root / "imgs", takes_per_gesture=2)
    out_path, payload = preprocess_dataset(
        img_dir,
        output=Path("artifacts/processed/img_features.jsonl"),
        workspace_root=fake_root,
    )
    assert out_path == (fake_root / "artifacts" / "processed" / "img_features.jsonl").resolve()
    assert payload["summary"]["total_samples"] == 24
    lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 24
    assert all(line["hand"] in {"left", "right"} for line in lines)
    assert all(len(line["features"]) == 210 for line in lines)

    escape_code = cli.main(["data", "preprocess", str(img_dir), "--output", "../escape.json"])
    assert escape_code == 1


def test_gestures_flag_includes_none_and_blocks_traversal_and_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(workspace, "WORKSPACE_ROOT", fake_root)

    img_dir = _write_image_sample_dataset(fake_root / "imgs", takes_per_gesture=2)
    # `--gestures` omits 'none' across collect/train, so validate & preprocess must allow 'none'.
    assert cli.main(["data", "validate", str(img_dir), "--gestures", "count_1", "count_2"]) == 0
    assert (
        cli.main(
            [
                "data",
                "preprocess",
                str(img_dir),
                "--gestures",
                "count_1",
                "count_2",
                "--output",
                "artifacts/processed/from_gestures.json",
            ]
        )
        == 0
    )
    # Conflicting --labels and --gestures or positional + --dataset must fail cleanly.
    assert (
        cli.main(
            [
                "data",
                "validate",
                str(img_dir),
                "--labels",
                "count_1",
                "--gestures",
                "count_1",
            ]
        )
        == 1
    )
    assert cli.main(["data", "validate", str(img_dir), "--dataset", str(fake_root / "other")]) == 1
    assert cli.main(["data", "validate", str(img_dir), "--min-takes-per-label", "0"]) == 1
    assert cli.main(["data", "preprocess", str(img_dir), "--validation-fraction", "1.5"]) == 1

    # Prevent overwriting input dataset or writing processed files inside an image-samples dir.
    jsonl_ds = _write_jsonl_dataset(fake_root / "artifacts" / "raw.jsonl")
    assert cli.main(["data", "preprocess", str(jsonl_ds), "--output", str(jsonl_ds)]) == 1
    assert cli.main(["data", "validate", str(jsonl_ds), "--report", str(jsonl_ds)]) == 1
    assert (
        cli.main(
            [
                "data",
                "preprocess",
                str(img_dir),
                "--output",
                str(img_dir / "nested" / "samples.jsonl"),
            ]
        )
        == 1
    )
    existing_dir = fake_root / "artifacts" / "dir_target"
    existing_dir.mkdir(parents=True)
    assert cli.main(["data", "preprocess", str(jsonl_ds), "--output", str(existing_dir)]) == 1

    # Image reference escaping dataset directory must be flagged invalid.
    outside_secret = fake_root / "secret.png"
    outside_secret.write_bytes(b"\x89PNG\r\n\x1a\nsecret")
    traversal_dir = fake_root / "traversal_imgs"
    take_dir = traversal_dir / "take-001"
    take_dir.mkdir(parents=True)
    (take_dir / "samples.jsonl").write_text(
        json.dumps(
            {
                "take_id": "t1",
                "hand": "left",
                "gesture": "count_1",
                "image": "../../secret.png",
                "landmarks": [list(pt) for pt in _pose("C")],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    traversal_report, _ = validate_dataset(traversal_dir)
    assert traversal_report.valid is False
    assert any("escapes dataset directory" in err for err in traversal_report.errors)

    # Duplicate take ID across distinct take manifests must be flagged invalid.
    dup_dir = fake_root / "dup_imgs"
    for folder in ("take-a", "take-b"):
        d = dup_dir / folder
        d.mkdir(parents=True)
        (d / "f.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        (d / "samples.jsonl").write_text(
            json.dumps(
                {
                    "take_id": "same-take",
                    "hand": "left",
                    "gesture": "count_1",
                    "image": "f.png",
                    "landmarks": [list(pt) for pt in _pose("C")],
                }
            )
            + "\n",
            encoding="utf-8",
        )
    dup_report, _ = validate_dataset(dup_dir)
    assert dup_report.valid is False
    assert any("duplicated across manifests" in err for err in dup_report.errors)
