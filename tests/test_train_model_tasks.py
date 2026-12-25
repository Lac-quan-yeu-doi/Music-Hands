import json
from pathlib import Path

import pytest

from music_hands.chords import GESTURES_BY_LABEL, LABELS, NO_CHORD
from music_hands.classifier import FEATURE_VERSION, ChordClassifier
from music_hands.cli import main as msh_main
from music_hands.collect import gesture_labels
from music_hands.core import workspace
from music_hands.dataset import Sample, append_take
from music_hands.gestures import FINGERTIPS, Point
from music_hands.tasks.model.manage import activate_model, list_models
from music_hands.tasks.training.compare import compare_runs
from music_hands.tasks.training.evaluate import evaluate_model
from music_hands.tasks.training.pipeline import run_training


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


def _write_synthetic_dataset(path: Path, labels: tuple[str, ...] = LABELS) -> Path:
    samples = [
        Sample(label, f"{label}-{take}", _pose(label, offset=take * 0.01 + frame * 0.001))
        for label in labels
        for take in range(4)
        for frame in range(3)
    ]
    for sample in samples:
        append_take(path, sample.label, sample.take, [sample.landmarks], labels=labels)
    return path


def _patch_workspace(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(workspace, "get_workspace_root", lambda: root)
    monkeypatch.setattr(
        "music_hands.tasks.training.pipeline.get_workspace_root",
        lambda: root,
    )
    monkeypatch.setattr(
        "music_hands.tasks.training.evaluate.get_workspace_root",
        lambda: root,
    )
    monkeypatch.setattr(
        "music_hands.tasks.training.compare.get_workspace_root",
        lambda: root,
    )
    monkeypatch.setattr(
        "music_hands.tasks.model.manage.get_workspace_root",
        lambda: root,
    )


def test_workspace_containment_and_run_id_validation(tmp_path: Path) -> None:
    inside = workspace.resolve_workspace_path(Path("artifacts/models/run-1"), tmp_path)
    assert inside == (tmp_path / "artifacts/models/run-1").resolve()

    with pytest.raises(ValueError, match="must stay inside workspace"):
        workspace.resolve_workspace_path(Path("../outside"), tmp_path)

    with pytest.raises(ValueError, match="must stay inside workspace"):
        workspace.resolve_workspace_path(tmp_path.parent / "escape.json", tmp_path)

    for bad_id in ("", " ", "..", ".", "a/b", "a\\b", " run-1"):
        with pytest.raises(ValueError, match="Invalid run id"):
            workspace.validate_run_id(bad_id)


def test_train_run_creates_versioned_artifacts_and_supports_config(tmp_path: Path) -> None:
    dataset = _write_synthetic_dataset(tmp_path / "datasets" / "samples.jsonl")

    result = run_training(
        dataset=dataset,
        output_dir=Path("artifacts/models"),
        run_id="run-v1",
        seed=7,
        workspace_root=tmp_path,
    )
    assert result.run_id == "run-v1"
    assert result.model_path.is_file()
    assert result.report_path.is_file()
    assert result.report["feature_version"] == FEATURE_VERSION
    assert result.report["classifier"]["macro_f1"] == pytest.approx(1.0)
    assert set(result.report["training_takes"]).isdisjoint(result.report["validation_takes"])
    assert ChordClassifier.load(result.model_path).predict(_pose("Am")).label == "Am"

    with pytest.raises(ValueError, match="already exists"):
        run_training(dataset=dataset, run_id="run-v1", workspace_root=tmp_path)

    with pytest.raises(ValueError, match="must stay inside workspace"):
        run_training(
            dataset=dataset,
            output_dir=Path("../escaped"),
            run_id="run-escape",
            workspace_root=tmp_path,
        )


def test_train_run_cli_with_toml_config_and_activate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    dataset = _write_synthetic_dataset(tmp_path / "samples.jsonl")
    config_file = tmp_path / "training.toml"
    config_file.write_text(
        f'dataset = "{dataset.as_posix()}"\n'
        'output_dir = "artifacts/models"\n'
        "validation_fraction = 0.25\n"
        "seed = 11\n"
        "min_confidence = 0.6\n",
        encoding="utf-8",
    )

    exit_code = msh_main(
        ["train", "run", "--config", str(config_file), "--run-id", "cfg-run", "--activate"]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Run ID: cfg-run" in output
    assert "Activated model: cfg-run" in output
    active_file = tmp_path / "artifacts" / "models" / "active.json"
    assert active_file.is_file()
    active_payload = json.loads(active_file.read_text(encoding="utf-8"))
    assert active_payload["run_id"] == "cfg-run"


def test_train_evaluate_cli_prints_metrics_and_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    dataset = _write_synthetic_dataset(tmp_path / "samples.jsonl")
    run = run_training(dataset=dataset, run_id="eval-run", activate=True, workspace_root=tmp_path)
    capsys.readouterr()

    report_out = Path("artifacts/eval_report.json")
    exit_code = msh_main(
        [
            "train",
            "evaluate",
            "--model",
            str(run.model_path),
            "--dataset",
            str(dataset),
            "--report",
            str(report_out),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Accuracy: 1.000" in stdout
    assert "Per-class metrics:" in stdout
    assert "Confusion matrix (rows=true, cols=predicted):" in stdout

    saved = json.loads((tmp_path / report_out).read_text(encoding="utf-8"))
    assert saved["classifier"]["macro_f1"] == pytest.approx(1.0)
    assert saved["num_samples"] == len(LABELS) * 4 * 3

    # Omitting --model uses active.json
    exit_code = msh_main(["train", "evaluate", "--dataset", str(dataset)])
    assert exit_code == 0
    assert "Accuracy: 1.000" in capsys.readouterr().out

    with pytest.raises(ValueError, match="must stay inside workspace"):
        evaluate_model(
            dataset=dataset,
            model=run.model_path,
            report_path=Path("../bad_report.json"),
            workspace_root=tmp_path,
        )


def test_train_compare_cli_reports_and_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    dataset = _write_synthetic_dataset(tmp_path / "samples.jsonl")
    run_a = run_training(
        dataset=dataset, run_id="run-a", seed=1, min_confidence=0.60, workspace_root=tmp_path
    )
    run_b = run_training(
        dataset=dataset, run_id="run-b", seed=2, min_confidence=0.70, workspace_root=tmp_path
    )

    compare_out = Path("artifacts/compare.json")
    exit_code = msh_main(
        [
            "train",
            "compare",
            str(run_a.run_dir),
            str(run_b.report_path),
            "--output",
            str(compare_out),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "run-a" in stdout
    assert "run-b" in stdout
    assert "Delta F1" in stdout
    assert "Best Macro F1:" in stdout

    saved = json.loads((tmp_path / compare_out).read_text(encoding="utf-8"))
    assert [row["name"] for row in saved] == ["run-a", "run-b"]

    # Direct classifier comparison evaluated on --dataset
    rows = compare_runs(
        targets=[run_a.model_path, run_b.model_path],
        dataset=dataset,
        workspace_root=tmp_path,
    )
    assert len(rows) == 2
    assert all(row.accuracy == pytest.approx(1.0) for row in rows)

    with pytest.raises(ValueError, match="at least 2"):
        compare_runs(targets=[run_a.report_path], workspace_root=tmp_path)


def test_model_list_and_activate_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    assert list_models(workspace_root=tmp_path) == []

    custom_labels = gesture_labels(["open_palm", "fist"])
    dataset = tmp_path / "custom.jsonl"
    for label in custom_labels:
        pose_ref = "C" if label == "open_palm" else ("G" if label == "fist" else NO_CHORD)
        for take in range(3):
            append_take(
                dataset,
                label,
                f"{label}-{take}",
                [_pose(pose_ref, offset=take * 0.01)],
                labels=custom_labels,
            )

    run_training(
        dataset=dataset,
        run_id="custom-v1",
        gestures=["open_palm", "fist"],
        workspace_root=tmp_path,
    )
    run_training(
        dataset=dataset,
        run_id="custom-v2",
        gestures=["open_palm", "fist"],
        workspace_root=tmp_path,
    )

    assert msh_main(["model", "activate", "custom-v2"]) == 0
    assert "Activated model: custom-v2" in capsys.readouterr().out

    assert msh_main(["model", "list"]) == 0
    list_out = capsys.readouterr().out
    assert "custom-v1" in list_out
    assert "custom-v2" in list_out
    assert FEATURE_VERSION in list_out
    assert "*       custom-v2" in list_out

    # Invalid or missing models are rejected
    invalid_model = tmp_path / "artifacts" / "models" / "broken.json"
    invalid_model.write_text('{"feature_version": "bad", "labels": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid chord classifier"):
        activate_model(invalid_model, workspace_root=tmp_path)

    with pytest.raises(ValueError, match="Model file not found"):
        activate_model("does-not-exist", workspace_root=tmp_path)
