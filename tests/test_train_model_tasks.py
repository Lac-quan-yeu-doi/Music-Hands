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


@pytest.mark.parametrize("extension", ["json", "jsonl"])
def test_train_run_consumes_preprocessed_cli_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extension: str
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    labels = ("count_1", "count_2", NO_CHORD)
    raw = tmp_path / "raw.jsonl"
    for label, reference in zip(labels, ("C", "F", NO_CHORD), strict=True):
        for take in range(4):
            append_take(raw, label, f"{label}-{take}", [_pose(reference, take * 0.01)], labels)
    output = tmp_path / f"processed.{extension}"
    assert (
        msh_main(
            [
                "data",
                "preprocess",
                str(raw),
                "--output",
                str(output),
                "--gestures",
                *labels[:-1],
                "--validation-fraction",
                "0.5",
                "--seed",
                "19",
            ]
        )
        == 0
    )
    if extension == "json":
        processed = json.loads(output.read_text(encoding="utf-8"))
        held_out = set(processed["val_takes"])
    else:
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        held_out = {row["take"] for row in rows if row["split"] == "val"}
    assert len(held_out) == 6
    assert msh_main(["train", "run", "--dataset", str(output), "--run-id", "processed"]) == 0
    assert msh_main(["model", "activate", "processed"]) == 0
    models = tmp_path / "artifacts/models"
    report = json.loads((models / "processed/report.json").read_text(encoding="utf-8"))
    assert set(report["validation_takes"]) == held_out
    assert set(report["training_takes"]).isdisjoint(held_out)
    assert report["geometry_baseline"] is None
    model = ChordClassifier.load(models / "processed/classifier.json")
    assert model.predict(_pose("C")).label == "count_1"
    assert json.loads((models / "active.json").read_text(encoding="utf-8"))["run_id"] == "processed"

    if extension == "json":
        validation_row = processed["val"][0]
        validation_row["take"] = next(
            row["take"] for row in processed["train"] if row["label"] == validation_row["label"]
        )
        output.write_text(json.dumps(processed), encoding="utf-8")
        with pytest.raises(ValueError, match="takes must be disjoint"):
            run_training(output, run_id="overlap", workspace_root=tmp_path)
        processed["feature_version"] = "incompatible"
        output.write_text(json.dumps(processed), encoding="utf-8")
        with pytest.raises(ValueError, match="feature version"):
            run_training(output, run_id="bad-version", workspace_root=tmp_path)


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


def test_training_config_rejects_unsafe_paths_and_malformed_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    dataset = _write_synthetic_dataset(tmp_path / "samples.jsonl")
    config_file = tmp_path / "training.toml"

    # PowerShell UTF-8 (BOM) config files remain readable.
    config_file.write_bytes(
        b"\xef\xbb\xbf"
        + (
            f'dataset = "{dataset.as_posix()}"\noutput_dir = "artifacts/models"\nseed = 5\n'
        ).encode()
    )
    assert msh_main(["train", "run", "--config", str(config_file), "--run-id", "bom-run"]) == 0
    assert "Run ID: bom-run" in capsys.readouterr().out

    invalid_bodies = (
        "dataset = 5\n",
        "gestures = 5\n",
        "seed = [1]\n",
        'activate = "yes"\n',
        'training = "not-a-table"\n',
        'validation_fraction = "0.2"\n',
    )
    for body in invalid_bodies:
        config_file.write_text(body, encoding="utf-8")
        assert msh_main(["train", "run", "--config", str(config_file)]) == 1
        captured = capsys.readouterr()
        assert "Error:" in captured.err

    outside_config = tmp_path.parent / "outside_training.toml"
    outside_config.write_text(
        f'dataset = "{dataset.as_posix()}"\noutput_dir = "artifacts/models"\n',
        encoding="utf-8",
    )
    try:
        assert msh_main(["train", "run", "--config", str(outside_config)]) == 1
        assert "must stay inside workspace" in capsys.readouterr().err
    finally:
        outside_config.unlink(missing_ok=True)


def test_evaluate_and_compare_harden_paths_reports_and_boms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    dataset = _write_synthetic_dataset(tmp_path / "samples.jsonl")
    run = run_training(
        dataset=dataset,
        output_dir=Path("artifacts/custom_models"),
        run_id="custom-run",
        seed=3,
        activate=True,
        workspace_root=tmp_path,
    )

    # Active model lookup honors a custom models directory.
    assert (
        msh_main(
            [
                "train",
                "evaluate",
                "--dataset",
                str(dataset),
                "--models-dir",
                "artifacts/custom_models",
            ]
        )
        == 0
    )
    assert "Accuracy: 1.000" in capsys.readouterr().out

    eval_report = Path("artifacts/custom_eval.json")
    assert (
        msh_main(
            [
                "train",
                "evaluate",
                "--model",
                str(run.model_path),
                "--dataset",
                str(dataset),
                "--report",
                str(eval_report),
            ]
        )
        == 0
    )
    capsys.readouterr()
    saved = json.loads((tmp_path / eval_report).read_text(encoding="utf-8"))
    assert saved["model_path"] == run.model_path.relative_to(tmp_path).as_posix()
    assert saved["dataset"] == dataset.relative_to(tmp_path).as_posix()

    outside_dataset = tmp_path.parent / "outside_samples.jsonl"
    assert (
        msh_main(
            [
                "train",
                "evaluate",
                "--model",
                str(run.model_path),
                "--dataset",
                str(outside_dataset),
            ]
        )
        == 1
    )
    assert "must stay inside workspace" in capsys.readouterr().err

    bad_report = tmp_path / "artifacts" / "bad_report.json"
    bad_report.parent.mkdir(parents=True, exist_ok=True)
    bad_report.write_text("{not json", encoding="utf-8")
    assert msh_main(["train", "compare", str(bad_report), str(run.report_path)]) == 1
    assert "Invalid report JSON" in capsys.readouterr().err

    bad_metrics = tmp_path / "artifacts" / "bad_metrics.json"
    bad_metrics.write_text('{"classifier": []}', encoding="utf-8")
    assert msh_main(["train", "compare", str(bad_metrics), str(run.report_path)]) == 1
    assert "Missing classifier metrics" in capsys.readouterr().err

    outside_report = tmp_path.parent / "outside_report.json"
    assert msh_main(["train", "compare", str(run.report_path), str(outside_report)]) == 1
    assert "must stay inside workspace" in capsys.readouterr().err

    bom_report = tmp_path / "artifacts" / "bom_report.json"
    bom_report.write_bytes(b"\xef\xbb\xbf" + run.report_path.read_bytes())
    assert msh_main(["train", "compare", str(bom_report), str(run.report_path)]) == 0
    assert "Best Macro F1:" in capsys.readouterr().out


def test_model_management_tolerates_malformed_reports_and_boms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_workspace(monkeypatch, tmp_path)
    dataset = _write_synthetic_dataset(tmp_path / "samples.jsonl")
    run = run_training(dataset=dataset, run_id="bom-run", workspace_root=tmp_path)

    # BOM-encoded classifier JSON and report JSON stay readable.
    run.model_path.write_bytes(b"\xef\xbb\xbf" + run.model_path.read_bytes())
    loaded = ChordClassifier.load(run.model_path)
    assert set(loaded.labels) == set(run.report["labels"])
    run.report_path.write_bytes(b"\xef\xbb\xbf" + run.report_path.read_bytes())

    bad_dir = tmp_path / "artifacts" / "models" / "bad-run"
    bad_dir.mkdir(parents=True)
    (bad_dir / "classifier.json").write_bytes(run.model_path.read_bytes())
    (bad_dir / "report.json").write_text("[]", encoding="utf-8")

    entries = {entry.run_id: entry for entry in list_models(workspace_root=tmp_path)}
    assert entries["bom-run"].accuracy == pytest.approx(1.0)
    assert entries["bad-run"].accuracy is None

    assert msh_main(["model", "activate", "bom-run"]) == 0
    capsys.readouterr()
    active_file = tmp_path / "artifacts" / "models" / "active.json"
    active_file.write_bytes(b"\xef\xbb\xbf" + active_file.read_bytes())
    assert msh_main(["model", "list"]) == 0
    list_out = capsys.readouterr().out
    assert "*       bom-run" in list_out
    assert "bad-run" in list_out

    active_file.write_text('{"model_path": 5}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid active model pointer"):
        list_models(workspace_root=tmp_path)
