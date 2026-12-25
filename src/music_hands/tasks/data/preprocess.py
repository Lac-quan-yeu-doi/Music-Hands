"""Preprocess validated datasets into take-disjoint feature splits."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from music_hands.classifier import FEATURE_PAIRS, FEATURE_VERSION, extract_features
from music_hands.core.workspace import resolve_output_path
from music_hands.dataset import Sample, split_by_take
from music_hands.tasks.data.validate import (
    resolve_expected_labels,
    resolve_input_dataset,
    validate_dataset,
)

DEFAULT_PROCESSED_OUTPUT = Path("artifacts/processed/dataset.json")


def _build_feature_rows(
    samples: Sequence[Sample],
    take_hands: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        features = extract_features(sample.landmarks)
        if features is None or len(features) != len(FEATURE_PAIRS):
            raise ValueError(f"Failed to extract 210 features for take {sample.take!r}")
        row: dict[str, Any] = {
            "label": sample.label,
            "take": sample.take,
            "features": list(features),
        }
        hand = take_hands.get(sample.take)
        if hand is not None:
            row["hand"] = hand
        rows.append(row)
    return rows


def preprocess_dataset(
    dataset_path: Path,
    *,
    output: Path | None = None,
    validation_fraction: float = 0.2,
    seed: int = 42,
    labels: Sequence[str] | None = None,
    workspace_root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Extract 210 normalized features, split by take, and write processed dataset."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    output_path = resolve_output_path(output, DEFAULT_PROCESSED_OUTPUT, root=workspace_root)
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"Output path must be a file, not a directory: {output_path}")
    if dataset_path.exists():
        resolved_ds = dataset_path.resolve()
        if output_path == resolved_ds or (
            dataset_path.is_dir() and output_path.is_relative_to(resolved_ds)
        ):
            raise ValueError("Output path must not overwrite or reside inside the input dataset")
    report, records = validate_dataset(dataset_path, allowed_labels=labels)
    if not report.valid:
        joined = "; ".join(report.errors[:5])
        raise ValueError(f"Dataset validation failed ({len(report.errors)} error(s)): {joined}")

    resolved_labels = tuple(labels) if labels else tuple(report.labels)
    take_hands = {record.take: record.hand for record in records if record.hand is not None}
    samples = [Sample(record.label, record.take, record.landmarks) for record in records]
    train_samples, val_samples = split_by_take(
        samples,
        validation_fraction=validation_fraction,
        seed=seed,
        labels=resolved_labels,
    )

    train_rows = _build_feature_rows(train_samples, take_hands)
    val_rows = _build_feature_rows(val_samples, take_hands)
    train_takes = sorted({sample.take for sample in train_samples})
    val_takes = sorted({sample.take for sample in val_samples})
    train_label_counts = Counter(sample.label for sample in train_samples)
    val_label_counts = Counter(sample.label for sample in val_samples)

    payload: dict[str, Any] = {
        "feature_version": FEATURE_VERSION,
        "num_features": len(FEATURE_PAIRS),
        "labels": list(resolved_labels),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "source_dataset": str(dataset_path),
        "summary": {
            "total_samples": len(train_rows) + len(val_rows),
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "train_takes": len(train_takes),
            "val_takes": len(val_takes),
            "train_label_counts": {label: train_label_counts[label] for label in resolved_labels},
            "val_label_counts": {label: val_label_counts[label] for label in resolved_labels},
        },
        "train_takes": train_takes,
        "val_takes": val_takes,
        "train": train_rows,
        "val": val_rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".jsonl":
        lines = [
            json.dumps(
                {"split": "train", "feature_version": FEATURE_VERSION, **row},
                allow_nan=False,
            )
            for row in train_rows
        ] + [
            json.dumps(
                {"split": "val", "feature_version": FEATURE_VERSION, **row},
                allow_nan=False,
            )
            for row in val_rows
        ]
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        output_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return output_path, payload


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure CLI arguments for `msh data preprocess`."""
    subparser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        help="Path to a JSONL dataset file or image-sample dataset directory.",
    )
    subparser.add_argument(
        "--dataset",
        dest="dataset_flag",
        type=Path,
        help="Path to a JSONL dataset file or image-sample dataset directory.",
    )
    subparser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON/JSONL path inside artifacts/ (default: artifacts/processed/dataset.json).",
    )
    subparser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Fraction of independent takes per label to hold out for validation (default: 0.2).",
    )
    subparser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for take-disjoint splitting (default: 42).",
    )
    subparser.add_argument(
        "--labels",
        dest="labels",
        nargs="+",
        help="Complete set of expected label names.",
    )
    subparser.add_argument(
        "--gestures",
        dest="gestures",
        nargs="+",
        help="Active gesture names ('none' is included automatically).",
    )
    subparser.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    try:
        dataset_path = resolve_input_dataset(args.dataset, args.dataset_flag)
        expected_labels = resolve_expected_labels(args.labels, getattr(args, "gestures", None))
        output_path, payload = preprocess_dataset(
            dataset_path,
            output=args.output,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            labels=expected_labels,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = payload["summary"]
    print(f"Preprocessed dataset written to: {output_path}")
    print(f"Feature version: {payload['feature_version']} ({payload['num_features']} features)")
    print(f"Train: {summary['train_samples']} sample(s) across {summary['train_takes']} take(s)")
    print(f"Val: {summary['val_samples']} sample(s) across {summary['val_takes']} take(s)")
    print(f"Labels ({len(payload['labels'])}): {', '.join(payload['labels'])}")
    return 0
