"""Evaluate a trained classifier JSON against a labeled dataset (`msh train evaluate`)."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from music_hands.classifier import FEATURE_VERSION, ChordClassifier
from music_hands.core.workspace import (
    DEFAULT_MODELS_DIR,
    get_workspace_root,
    resolve_workspace_path,
    to_workspace_relative,
)
from music_hands.dataset import load_samples
from music_hands.tasks.model.manage import resolve_active_model_path


def evaluate_model(
    dataset: Path,
    model: Path | None = None,
    min_confidence: float = 0.65,
    report_path: Path | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained model JSON on a dataset and optionally write a report."""
    if not 0 < min_confidence <= 1:
        raise ValueError("min_confidence must be greater than 0 and at most 1")

    root = (workspace_root or get_workspace_root()).resolve()
    resolved_model = (
        resolve_workspace_path(model, root)
        if model is not None
        else resolve_active_model_path(models_dir, root)
    )
    resolved_dataset = resolve_workspace_path(dataset, root)

    classifier = ChordClassifier.load(resolved_model)
    samples = load_samples(resolved_dataset, classifier.labels)
    if not samples:
        raise ValueError(f"Dataset is empty: {resolved_dataset}")

    from music_hands.train import evaluate as compute_metrics

    true_labels = [sample.label for sample in samples]
    predicted_labels = [
        classifier.predict(sample.landmarks, min_confidence).label for sample in samples
    ]
    metrics = compute_metrics(true_labels, predicted_labels, classifier.labels)

    result: dict[str, Any] = {
        "model_path": to_workspace_relative(resolved_model, root),
        "dataset": to_workspace_relative(resolved_dataset, root),
        "feature_version": FEATURE_VERSION,
        "labels": list(classifier.labels),
        "min_confidence": min_confidence,
        "num_samples": len(samples),
        "label_counts": dict(Counter(true_labels)),
        "classifier": metrics,
    }

    if report_path is not None:
        resolved_report = resolve_workspace_path(report_path, root)
        resolved_report.parent.mkdir(parents=True, exist_ok=True)
        resolved_report.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return result


def format_evaluation_summary(result: dict[str, Any]) -> str:
    """Format accuracy, per-class metrics, and confusion matrix for terminal output."""
    labels: list[str] = result["labels"]
    metrics = result["classifier"]
    per_label = metrics["per_label"]
    matrix: list[list[int]] = metrics["confusion_matrix"]

    lines = [
        f"Model: {result['model_path']}",
        f"Dataset: {result['dataset']} ({result['num_samples']} samples)",
        f"Accuracy: {metrics['accuracy']:.3f}",
        f"Macro F1: {metrics['macro_f1']:.3f}",
        "",
        "Per-class metrics:",
    ]

    headers = ("Label", "Precision", "Recall", "F1", "Support")
    rows = [
        (
            label,
            f"{per_label[label]['precision']:.3f}",
            f"{per_label[label]['recall']:.3f}",
            f"{per_label[label]['f1-score']:.3f}",
            str(int(per_label[label]["support"])),
        )
        for label in labels
    ]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    lines.append("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))

    lines.extend(["", "Confusion matrix (rows=true, cols=predicted):"])
    label_width = max(len("true\\pred"), *(len(label) for label in labels))
    col_widths = [max(len(label), 5) for label in labels]
    header_cells = ["true\\pred".ljust(label_width)] + [
        labels[i].rjust(col_widths[i]) for i in range(len(labels))
    ]
    lines.append("  ".join(header_cells))
    for row_idx, label in enumerate(labels):
        row_cells = [label.ljust(label_width)] + [
            str(matrix[row_idx][col_idx]).rjust(col_widths[col_idx])
            for col_idx in range(len(labels))
        ]
        lines.append("  ".join(row_cells))

    return "\n".join(lines)


def _run_cli(args: argparse.Namespace) -> int:
    result = evaluate_model(
        dataset=args.dataset,
        model=args.model,
        min_confidence=args.min_confidence,
        report_path=args.report,
        models_dir=args.models_dir,
    )

    print(format_evaluation_summary(result))
    if args.report is not None:
        print(f"\nReport saved to {args.report}")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register arguments for `msh train evaluate`."""
    subparser.add_argument(
        "--model",
        type=Path,
        help="Path to trained classifier JSON (defaults to active model)",
    )
    subparser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to labeled landmark JSONL dataset",
    )
    subparser.add_argument(
        "--min-confidence",
        type=float,
        default=0.65,
        help="Minimum prediction confidence threshold (default: 0.65)",
    )
    subparser.add_argument(
        "--report",
        type=Path,
        help="Optional output path for JSON evaluation report (inside workspace)",
    )
    subparser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing the active model pointer (default: artifacts/models)",
    )
    subparser.set_defaults(handler=_run_cli)
