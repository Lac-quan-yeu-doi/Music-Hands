"""List and activate versioned gesture classifier models."""

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from music_hands.classifier import FEATURE_VERSION, ChordClassifier
from music_hands.core.workspace import (
    ACTIVE_MODEL_FILENAME,
    DEFAULT_MODELS_DIR,
    get_workspace_root,
    resolve_workspace_path,
    to_workspace_relative,
)


@dataclass(frozen=True)
class ModelEntry:
    run_id: str
    model_path: Path
    feature_version: str
    labels: tuple[str, ...]
    active: bool
    accuracy: float | None = None
    macro_f1: float | None = None
    created_at: str | None = None


def read_active_model(
    models_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any] | None:
    """Read the active model pointer JSON if present."""
    root = (workspace_root or get_workspace_root()).resolve()
    resolved_dir = resolve_workspace_path(models_dir or DEFAULT_MODELS_DIR, root)
    active_file = resolved_dir / ACTIVE_MODEL_FILENAME
    if not active_file.is_file():
        return None
    try:
        payload = json.loads(active_file.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid active model pointer: {active_file}") from error
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("model_path"), str)
        or not payload["model_path"].strip()
    ):
        raise ValueError(f"Invalid active model pointer: {active_file}")
    return payload


def resolve_active_model_path(
    models_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> Path:
    """Return the validated path to the currently active model JSON."""
    root = (workspace_root or get_workspace_root()).resolve()
    payload = read_active_model(models_dir, root)
    if payload is None:
        raise ValueError("No active model is configured. Pass --model or run 'msh model activate'.")
    model_path = resolve_workspace_path(Path(str(payload["model_path"])), root)
    if not model_path.is_file():
        raise ValueError(f"Active model file does not exist: {model_path}")
    return model_path


def _read_run_report(run_dir: Path) -> tuple[float | None, float | None, str | None]:
    report_path = run_dir / "report.json"
    if not report_path.is_file():
        return None, None, None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None, None, None
    if not isinstance(report, dict):
        return None, None, None
    metrics = report.get("classifier")
    if not isinstance(metrics, dict):
        return None, None, None
    accuracy = metrics.get("accuracy")
    macro_f1 = metrics.get("macro_f1")
    created_at = report.get("created_at")
    return (
        float(accuracy)
        if isinstance(accuracy, int | float) and not isinstance(accuracy, bool)
        else None,
        float(macro_f1)
        if isinstance(macro_f1, int | float) and not isinstance(macro_f1, bool)
        else None,
        str(created_at) if isinstance(created_at, str) else None,
    )


def list_models(
    models_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> list[ModelEntry]:
    """Discover valid trained models in `models_dir`."""
    root = (workspace_root or get_workspace_root()).resolve()
    resolved_dir = resolve_workspace_path(models_dir or DEFAULT_MODELS_DIR, root)
    if not resolved_dir.exists():
        return []

    active_payload = read_active_model(resolved_dir, root)
    active_path: Path | None = None
    active_run_id: str | None = None
    if active_payload is not None:
        raw_run_id = active_payload.get("run_id")
        active_run_id = raw_run_id if isinstance(raw_run_id, str) else None
        try:
            active_path = resolve_workspace_path(Path(str(active_payload["model_path"])), root)
        except ValueError:
            active_path = None

    entries: list[ModelEntry] = []
    for item in sorted(resolved_dir.iterdir(), key=lambda p: p.name):
        if item.is_dir():
            candidate = item / "classifier.json"
            if not candidate.is_file():
                continue
            run_id = item.name
            accuracy, macro_f1, created_at = _read_run_report(item)
        elif item.is_file() and item.suffix == ".json" and item.name != ACTIVE_MODEL_FILENAME:
            candidate = item
            run_id = item.stem
            accuracy, macro_f1, created_at = None, None, None
        else:
            continue

        try:
            classifier = ChordClassifier.load(candidate)
        except (OSError, ValueError):
            continue

        is_active = (active_path is not None and candidate.resolve() == active_path) or (
            active_run_id is not None and run_id == active_run_id
        )
        entries.append(
            ModelEntry(
                run_id=run_id,
                model_path=candidate,
                feature_version=FEATURE_VERSION,
                labels=classifier.labels,
                active=is_active,
                accuracy=accuracy,
                macro_f1=macro_f1,
                created_at=created_at,
            )
        )
    return entries


def activate_model(
    target: str | Path,
    models_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Validate a model JSON and write the active model pointer inside `models_dir`."""
    root = (workspace_root or get_workspace_root()).resolve()
    resolved_dir = resolve_workspace_path(models_dir or DEFAULT_MODELS_DIR, root)
    target_str = str(target)

    run_candidate = resolve_workspace_path(resolved_dir / target_str / "classifier.json", root)
    if run_candidate.is_file():
        model_path = run_candidate
        run_id = target_str
    else:
        resolved_target = resolve_workspace_path(Path(target_str), root)
        if resolved_target.is_dir() and (resolved_target / "classifier.json").is_file():
            model_path = resolved_target / "classifier.json"
            run_id = resolved_target.name
        else:
            model_path = resolved_target
            run_id = (
                model_path.parent.name if model_path.name == "classifier.json" else model_path.stem
            )

    if not model_path.is_file():
        raise ValueError(f"Model file not found: {model_path}")

    classifier = ChordClassifier.load(model_path)
    payload: dict[str, Any] = {
        "run_id": run_id,
        "model_path": to_workspace_relative(model_path, root),
        "feature_version": FEATURE_VERSION,
        "labels": list(classifier.labels),
        "activated_at": datetime.now(UTC).isoformat(),
    }
    resolved_dir.mkdir(parents=True, exist_ok=True)
    active_file = resolve_workspace_path(resolved_dir / ACTIVE_MODEL_FILENAME, root)
    active_file.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def format_models_table(
    entries: list[ModelEntry],
    workspace_root: Path | None = None,
) -> str:
    """Format discovered models as an aligned text table."""
    if not entries:
        return "No trained models found."
    root = (workspace_root or get_workspace_root()).resolve()
    headers = ("Active", "Run ID", "Feature Version", "Classes", "Accuracy", "Macro F1", "Path")
    rows: list[tuple[str, ...]] = []
    for entry in entries:
        rows.append(
            (
                "*" if entry.active else "",
                entry.run_id,
                entry.feature_version,
                ", ".join(entry.labels),
                f"{entry.accuracy:.3f}" if entry.accuracy is not None else "-",
                f"{entry.macro_f1:.3f}" if entry.macro_f1 is not None else "-",
                to_workspace_relative(entry.model_path, root),
            )
        )
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    lines = [
        "  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))),
        "  ".join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def _run_list(args: argparse.Namespace) -> int:
    entries = list_models(args.models_dir)
    if not entries:
        print(f"No trained models found in {args.models_dir}.")
        return 0
    print(format_models_table(entries))
    return 0


def _run_activate(args: argparse.Namespace) -> int:
    payload = activate_model(args.target, args.models_dir)
    print(f"Activated model: {payload['run_id']} ({payload['model_path']})")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register `msh model` subcommands (`list`, `activate`)."""
    model_subparsers = subparser.add_subparsers(dest="command", required=True)

    list_parser = model_subparsers.add_parser("list", help="List available trained models")
    list_parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing versioned model runs (default: artifacts/models)",
    )
    list_parser.set_defaults(handler=_run_list)

    activate_parser = model_subparsers.add_parser(
        "activate", help="Set the active model pointer for runtime use"
    )
    activate_parser.add_argument(
        "target",
        help="Run ID inside --models-dir or path to a classifier JSON / run directory",
    )
    activate_parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing versioned model runs (default: artifacts/models)",
    )
    activate_parser.set_defaults(handler=_run_activate)
