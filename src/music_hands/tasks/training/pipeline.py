"""Configurable training pipeline (`msh train run`)."""

import argparse
import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from music_hands.classifier import FEATURE_VERSION
from music_hands.collect import gesture_labels
from music_hands.core.processed_dataset import load_processed_dataset
from music_hands.core.workspace import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_MODELS_DIR,
    get_workspace_root,
    resolve_workspace_path,
    to_workspace_relative,
    validate_run_id,
)
from music_hands.dataset import load_samples
from music_hands.tasks.model.manage import activate_model

DEFAULT_DATASET_PATH = DEFAULT_ARTIFACTS_DIR / "gesture_samples.jsonl"


@dataclass(frozen=True)
class TrainingResult:
    run_id: str
    run_dir: Path
    model_path: Path
    report_path: Path
    report: dict[str, Any]


def generate_run_id() -> str:
    """Create a sortable, unique run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"run-{stamp}-{uuid4().hex[:6]}"


def load_training_config(
    config_path: Path,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Load training settings from a workspace TOML file."""
    root = (workspace_root or get_workspace_root()).resolve()
    resolved_path = resolve_workspace_path(config_path, root)
    data = tomllib.loads(resolved_path.read_text(encoding="utf-8-sig"))
    if "training" in data:
        if not isinstance(data["training"], dict):
            raise ValueError("[training] in the training config must be a TOML table")
        return data["training"]
    return data


def _config_path(value: object, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Training config {name!r} must be a non-empty path string")
    return Path(value)


def _config_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Training config {name!r} must be an integer")
    return value


def _config_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Training config {name!r} must be a number")
    return float(value)


def _config_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Training config {name!r} must be true or false")
    return value


def _config_gestures(value: object) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("Training config 'gestures' must be a list of gesture names")
    return value


def run_training(
    dataset: Path,
    output_dir: Path = DEFAULT_MODELS_DIR,
    run_id: str | None = None,
    validation_fraction: float = 0.2,
    seed: int = 42,
    min_confidence: float = 0.65,
    gestures: Sequence[str] | None = None,
    activate: bool = False,
    workspace_root: Path | None = None,
) -> TrainingResult:
    """Train a classifier and write versioned model and report artifacts."""
    if not 0 < min_confidence <= 1:
        raise ValueError("min_confidence must be greater than 0 and at most 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    root = (workspace_root or get_workspace_root()).resolve()
    resolved_models_dir = resolve_workspace_path(output_dir, root)
    resolved_dataset = resolve_workspace_path(dataset, root)
    chosen_run_id = validate_run_id(run_id) if run_id is not None else generate_run_id()
    run_dir = resolve_workspace_path(resolved_models_dir / chosen_run_id, root)
    if run_dir.exists() and not run_dir.is_dir():
        raise ValueError(f"Run path already exists and is not a directory: {run_dir}")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"Run directory already exists and is not empty: {run_dir}")

    from music_hands.train import train_and_evaluate, train_processed

    labels = gesture_labels(gestures)
    processed = load_processed_dataset(resolved_dataset)
    if processed is None:
        classifier, base_report = train_and_evaluate(
            load_samples(resolved_dataset, labels),
            validation_fraction=validation_fraction,
            seed=seed,
            min_confidence=min_confidence,
            classes=labels,
        )
    else:
        if gestures is not None and set(labels) != set(processed.labels):
            raise ValueError("Configured gestures must match the processed dataset labels")
        classifier, base_report = train_processed(processed, min_confidence)

    model_path = resolve_workspace_path(run_dir / "classifier.json", root)
    report_path = resolve_workspace_path(run_dir / "report.json", root)
    classifier.save(model_path)

    report: dict[str, Any] = {
        "run_id": chosen_run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "feature_version": FEATURE_VERSION,
        "dataset": to_workspace_relative(resolved_dataset, root),
        "model_path": to_workspace_relative(model_path, root),
        **base_report,
        "labels": list(base_report["labels"]),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if activate:
        activate_model(model_path, models_dir=resolved_models_dir, workspace_root=root)

    return TrainingResult(
        run_id=chosen_run_id,
        run_dir=run_dir,
        model_path=model_path,
        report_path=report_path,
        report=report,
    )


def _resolve_cli_options(args: argparse.Namespace) -> dict[str, Any]:
    root = get_workspace_root().resolve()
    config: dict[str, Any] = {}
    if args.config is not None:
        config = load_training_config(args.config, root)

    config_dataset = _config_path(config["dataset"], "dataset") if "dataset" in config else None
    config_output_dir = (
        _config_path(config["output_dir"], "output_dir") if "output_dir" in config else None
    )
    config_run_id: str | None = None
    if "run_id" in config:
        if not isinstance(config["run_id"], str):
            raise ValueError("Training config 'run_id' must be a string")
        config_run_id = config["run_id"]
    config_validation_fraction = (
        _config_float(config["validation_fraction"], "validation_fraction")
        if "validation_fraction" in config
        else 0.2
    )
    config_seed = _config_int(config["seed"], "seed") if "seed" in config else 42
    config_min_confidence = (
        _config_float(config["min_confidence"], "min_confidence")
        if "min_confidence" in config
        else 0.65
    )
    config_gestures = _config_gestures(config["gestures"]) if "gestures" in config else None
    config_activate = (
        _config_bool(config["activate"], "activate") if "activate" in config else False
    )

    dataset = args.dataset or (
        config_dataset if config_dataset is not None else DEFAULT_DATASET_PATH
    )
    output_dir = args.output_dir or (
        config_output_dir if config_output_dir is not None else DEFAULT_MODELS_DIR
    )
    run_id = args.run_id if args.run_id is not None else config_run_id
    validation_fraction = (
        args.validation_fraction
        if args.validation_fraction is not None
        else config_validation_fraction
    )
    seed = args.seed if args.seed is not None else config_seed
    min_confidence = (
        args.min_confidence if args.min_confidence is not None else config_min_confidence
    )
    gestures = args.gestures if args.gestures is not None else config_gestures
    activate = bool(args.activate or config_activate)
    return {
        "dataset": dataset,
        "output_dir": output_dir,
        "run_id": run_id,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "min_confidence": min_confidence,
        "gestures": gestures,
        "activate": activate,
    }


def _run_cli(args: argparse.Namespace) -> int:
    options = _resolve_cli_options(args)
    result = run_training(**options)

    metrics = result.report["classifier"]
    print(f"Run ID: {result.run_id}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Macro F1: {metrics['macro_f1']:.3f}")
    if result.report.get("geometry_baseline") is not None:
        baseline = result.report["geometry_baseline"]
        print(f"Geometry baseline macro F1: {baseline['macro_f1']:.3f}")
    print(f"Classifier saved to {result.model_path}")
    print(f"Report saved to {result.report_path}")
    if options["activate"]:
        print(f"Activated model: {result.run_id}")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register arguments for `msh train run`."""
    subparser.add_argument("--config", type=Path, help="Optional TOML training configuration")
    subparser.add_argument(
        "--dataset",
        type=Path,
        help="Raw landmarks or a processed JSON/JSONL dataset (default: artifacts/gesture_samples.jsonl)",
    )
    subparser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for versioned model runs (default: artifacts/models)",
    )
    subparser.add_argument("--run-id", help="Explicit run identifier (default: generated)")
    subparser.add_argument(
        "--validation-fraction", type=float, help="Raw dataset validation fraction"
    )
    subparser.add_argument("--seed", type=int, help="Raw dataset take split seed")
    subparser.add_argument("--min-confidence", type=float, help="Minimum prediction confidence")
    subparser.add_argument(
        "--gestures",
        nargs="+",
        help="Custom gesture names (excluding 'none') matching dataset labels",
    )
    subparser.add_argument(
        "--activate",
        action="store_true",
        help="Set the newly trained model as active in --output-dir/active.json",
    )
    subparser.set_defaults(handler=_run_cli)
