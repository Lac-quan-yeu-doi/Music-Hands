"""Compare two or more training reports or trained models (`msh train compare`)."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from music_hands.classifier import FEATURE_VERSION
from music_hands.core.workspace import get_workspace_root, resolve_workspace_path
from music_hands.tasks.training.evaluate import evaluate_model


@dataclass(frozen=True)
class ComparisonRow:
    name: str
    accuracy: float
    macro_f1: float
    delta_f1: float
    samples_summary: str
    num_classes: int
    min_confidence: float | None
    feature_version: str
    source: str


def _load_report_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid report JSON: {path}") from error
    if not isinstance(payload, dict) or "classifier" not in payload:
        raise ValueError(f"Missing classifier metrics in report: {path}")
    return payload


def _resolve_target_report(
    target: Path,
    dataset: Path | None,
    min_confidence: float,
    root: Path,
) -> tuple[str, dict[str, Any], str]:
    candidate = (target if target.is_absolute() else root / target).resolve()
    if not candidate.exists():
        raise ValueError(f"Comparison target does not exist: {target}")

    if candidate.is_dir():
        model_file = candidate / "classifier.json"
        report_file = candidate / "report.json"
        if dataset is not None and model_file.is_file():
            report = evaluate_model(
                dataset=dataset,
                model=model_file,
                min_confidence=min_confidence,
                workspace_root=root,
            )
            return candidate.name, report, str(model_file)
        if report_file.is_file():
            report = _load_report_json(report_file)
            name = str(report.get("run_id") or candidate.name)
            return name, report, str(report_file)
        raise ValueError(f"No report.json or classifier.json found in directory: {target}")

    if candidate.name == "classifier.json" or (
        candidate.suffix == ".json" and "classifier" not in _safe_read_keys(candidate)
    ):
        if dataset is not None:
            report = evaluate_model(
                dataset=dataset,
                model=candidate,
                min_confidence=min_confidence,
                workspace_root=root,
            )
            name = candidate.parent.name if candidate.name == "classifier.json" else candidate.stem
            return name, report, str(candidate)
        sibling_report = candidate.parent / "report.json"
        if sibling_report.is_file():
            report = _load_report_json(sibling_report)
            name = str(report.get("run_id") or candidate.parent.name)
            return name, report, str(sibling_report)
        raise ValueError(
            f"Target {target} is a model without a report.json; pass --dataset to evaluate it."
        )

    report = _load_report_json(candidate)
    name = str(report.get("run_id") or candidate.parent.name or candidate.stem)
    return name, report, str(candidate)


def _safe_read_keys(path: Path) -> set[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    return set(data.keys()) if isinstance(data, dict) else set()


def compare_runs(
    targets: Sequence[Path],
    dataset: Path | None = None,
    min_confidence: float = 0.65,
    output: Path | None = None,
    workspace_root: Path | None = None,
) -> list[ComparisonRow]:
    """Load or evaluate 2+ targets and return side-by-side comparison rows."""
    if len(targets) < 2:
        raise ValueError("Provide at least 2 reports or models to compare")
    if not 0 < min_confidence <= 1:
        raise ValueError("min_confidence must be greater than 0 and at most 1")

    root = (workspace_root or get_workspace_root()).resolve()
    resolved_entries = [
        _resolve_target_report(target, dataset, min_confidence, root) for target in targets
    ]
    baseline_f1 = float(resolved_entries[0][1]["classifier"]["macro_f1"])

    rows: list[ComparisonRow] = []
    for name, report, source in resolved_entries:
        metrics = report["classifier"]
        macro_f1 = float(metrics["macro_f1"])
        accuracy = float(metrics["accuracy"])
        if "training_samples" in report and "validation_samples" in report:
            samples_summary = f"{report['training_samples']}/{report['validation_samples']}"
        else:
            samples_summary = str(report.get("num_samples", "-"))
        labels = report.get("labels", [])
        min_conf = report.get("min_confidence")
        rows.append(
            ComparisonRow(
                name=name,
                accuracy=accuracy,
                macro_f1=macro_f1,
                delta_f1=macro_f1 - baseline_f1,
                samples_summary=samples_summary,
                num_classes=len(labels),
                min_confidence=float(min_conf) if isinstance(min_conf, int | float) else None,
                feature_version=str(report.get("feature_version", FEATURE_VERSION)),
                source=source,
            )
        )

    if output is not None:
        resolved_output = resolve_workspace_path(output, root)
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "name": row.name,
                "accuracy": row.accuracy,
                "macro_f1": row.macro_f1,
                "delta_f1": row.delta_f1,
                "samples": row.samples_summary,
                "num_classes": row.num_classes,
                "min_confidence": row.min_confidence,
                "feature_version": row.feature_version,
                "source": row.source,
            }
            for row in rows
        ]
        resolved_output.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return rows


def format_comparison_table(rows: Sequence[ComparisonRow]) -> str:
    """Format comparison rows into an aligned side-by-side table."""
    headers = (
        "Run / Model",
        "Accuracy",
        "Macro F1",
        "Delta F1",
        "Samples",
        "Classes",
        "Min Conf",
        "Feature Version",
    )
    table_rows = [
        (
            row.name,
            f"{row.accuracy:.3f}",
            f"{row.macro_f1:.3f}",
            f"{row.delta_f1:+.3f}",
            row.samples_summary,
            str(row.num_classes),
            f"{row.min_confidence:.2f}" if row.min_confidence is not None else "-",
            row.feature_version,
        )
        for row in rows
    ]
    widths = [max(len(headers[i]), *(len(r[i]) for r in table_rows)) for i in range(len(headers))]
    lines = [
        "  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))),
        "  ".join("-" * widths[i] for i in range(len(headers))),
    ]
    for r in table_rows:
        lines.append("  ".join(r[i].ljust(widths[i]) for i in range(len(headers))))

    best = max(rows, key=lambda item: (item.macro_f1, item.accuracy))
    lines.append("")
    lines.append(f"Best Macro F1: {best.name} ({best.macro_f1:.3f}, accuracy {best.accuracy:.3f})")
    return "\n".join(lines)


def _run_cli(args: argparse.Namespace) -> int:
    try:
        rows = compare_runs(
            targets=args.targets,
            dataset=args.dataset,
            min_confidence=args.min_confidence,
            output=args.output,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error

    print(format_comparison_table(rows))
    if args.output is not None:
        print(f"\nComparison saved to {args.output}")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register arguments for `msh train compare`."""
    subparser.add_argument(
        "targets",
        nargs="+",
        type=Path,
        help="Two or more report JSONs, run directories, or classifier JSONs",
    )
    subparser.add_argument(
        "--dataset",
        type=Path,
        help="Optional dataset JSONL to evaluate models on directly",
    )
    subparser.add_argument(
        "--min-confidence",
        type=float,
        default=0.65,
        help="Minimum prediction confidence when evaluating with --dataset (default: 0.65)",
    )
    subparser.add_argument(
        "--output",
        type=Path,
        help="Optional output path for comparison JSON (inside workspace)",
    )
    subparser.set_defaults(handler=_run_cli)
