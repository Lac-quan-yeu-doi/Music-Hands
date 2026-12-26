"""Validate landmark JSONL and image-sample datasets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from music_hands.chords import NO_CHORD
from music_hands.classifier import extract_features
from music_hands.core.workspace import resolve_workspace_path, workspace_root
from music_hands.gestures import Point

VALID_HANDS = frozenset({"left", "right"})
IMAGE_PATH_KEYS = ("image", "image_path", "crop_path", "frame_path", "file")
DEFAULT_VALIDATION_REPORT = Path("artifacts/reports/validation_report.json")


@dataclass(frozen=True)
class DatasetRecord:
    """A validated dataset sample loaded from JSONL or an image-sample take."""

    label: str
    take: str
    landmarks: tuple[Point, ...]
    hand: str | None = None
    source: Path | None = None
    line_number: int = 0


@dataclass(frozen=True)
class ValidationReport:
    """Structured summary of dataset validation results."""

    dataset_path: str
    dataset_format: str
    valid: bool
    total_records: int
    valid_records: int
    labels: list[str]
    label_counts: dict[str, int]
    take_counts: dict[str, int]
    hand_counts: dict[str, int]
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_dataset_files(dataset_path: Path) -> tuple[str, list[Path]]:
    """Identify dataset format and return manifest file paths."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    if dataset_path.is_file():
        return "jsonl", [dataset_path]
    if dataset_path.is_dir():
        manifests = sorted(dataset_path.rglob("samples.jsonl"))
        if not manifests:
            raise ValueError(f"No samples.jsonl files found under {dataset_path}")
        return "image-samples", manifests
    raise ValueError(f"Unsupported dataset path: {dataset_path}")


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_landmarks(raw: object) -> tuple[Point, ...] | None:
    """Parse 21 3D landmarks and verify palm-normalized feature extractability."""
    if not isinstance(raw, list) or len(raw) != 21:
        return None
    points: list[Point] = []
    for item in raw:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not all(_is_finite_number(v) for v in item)
        ):
            return None
        points.append((float(item[0]), float(item[1]), float(item[2])))
    parsed = tuple(points)
    if extract_features(parsed) is None:
        return None
    return parsed


def resolve_expected_labels(
    labels: Sequence[str] | None,
    gestures: Sequence[str] | None,
) -> tuple[str, ...] | None:
    """Resolve explicit `--labels` or active `--gestures` (which auto-includes `'none'`)."""
    if labels is not None and gestures is not None:
        raise ValueError("Specify either --labels or --gestures, not both")
    if gestures is not None:
        if any(not name.strip() or name != name.strip() for name in gestures):
            raise ValueError("Gesture names must be non-empty without surrounding whitespace")
        return tuple(dict.fromkeys((*gestures, NO_CHORD)))
    if labels is not None:
        if any(not name.strip() or name != name.strip() for name in labels):
            raise ValueError("Label names must be non-empty without surrounding whitespace")
        return tuple(dict.fromkeys(labels))
    return None


def resolve_input_dataset(positional: Path | None, flag: Path | None) -> Path:
    """Resolve the input dataset path, rejecting conflicting positional and `--dataset` args."""
    if positional is not None and flag is not None and positional != flag:
        raise ValueError("Specify the dataset either positionally or with --dataset, not both")
    dataset_path = flag or positional or Path("artifacts/gesture_samples.jsonl")
    if not dataset_path.exists() and not dataset_path.is_absolute():
        candidate = workspace_root() / dataset_path
        if candidate.exists():
            return candidate
    return dataset_path


def _check_image_reference(
    row: dict[str, Any],
    manifest_path: Path,
    dataset_root: Path,
    location: str,
) -> str | None:
    root_resolved = dataset_root.resolve()
    for key in IMAGE_PATH_KEYS:
        if key not in row:
            continue
        value = row[key]
        if not isinstance(value, str) or not value.strip():
            return f"{location}: field {key!r} must be a non-empty path string"
        raw_path = Path(value)
        if raw_path.is_absolute():
            return f"{location}: referenced image path escapes dataset directory ({value})"
        candidate = manifest_path.parent / raw_path
        if not candidate.exists():
            candidate = dataset_root / raw_path
        resolved_candidate = candidate.resolve()
        if not resolved_candidate.is_relative_to(root_resolved):
            return f"{location}: referenced image path escapes dataset directory ({value})"
        if not resolved_candidate.is_file() or resolved_candidate.stat().st_size == 0:
            return f"{location}: referenced image file missing or empty ({value})"
    return None


def _validate_manifest_file(
    manifest_path: Path,
    dataset_format: str,
    dataset_root: Path,
    allowed_labels: set[str] | None,
) -> tuple[int, list[DatasetRecord], list[str]]:
    total = 0
    records: list[DatasetRecord] = []
    errors: list[str] = []

    with manifest_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            total += 1
            location = f"{manifest_path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{location}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(row, dict):
                errors.append(f"{location}: record must be a JSON object")
                continue

            if dataset_format == "image-samples":
                raw_label = row.get("gesture") if "gesture" in row else row.get("label")
                raw_take = row.get("take_id") if "take_id" in row else row.get("take")
            else:
                raw_label = row.get("label")
                raw_take = row.get("take")

            row_errors: list[str] = []
            if not isinstance(raw_label, str) or not raw_label.strip():
                row_errors.append(f"{location}: missing or empty gesture/label")
            elif allowed_labels is not None and raw_label not in allowed_labels:
                row_errors.append(f"{location}: unexpected label {raw_label!r}")

            if not isinstance(raw_take, str) or not raw_take.strip():
                row_errors.append(f"{location}: missing or empty take identifier")

            raw_hand = row.get("hand")
            hand: str | None = None
            if raw_hand is not None:
                if not isinstance(raw_hand, str) or raw_hand not in VALID_HANDS:
                    row_errors.append(
                        f"{location}: invalid hand {raw_hand!r} (expected left/right)"
                    )
                else:
                    hand = raw_hand

            if "frame_index" in row:
                idx = row["frame_index"]
                if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                    row_errors.append(f"{location}: frame_index must be a non-negative integer")

            if "timestamp_ms" in row and (
                not _is_finite_number(row["timestamp_ms"]) or float(row["timestamp_ms"]) < 0
            ):
                row_errors.append(f"{location}: timestamp_ms must be a non-negative number")

            landmarks = parse_landmarks(row.get("landmarks"))
            if landmarks is None:
                row_errors.append(
                    f"{location}: landmarks must contain 21 valid 3D coordinates with non-zero palm scale"
                )

            if dataset_format == "image-samples":
                img_error = _check_image_reference(row, manifest_path, dataset_root, location)
                if img_error is not None:
                    row_errors.append(img_error)

            if row_errors:
                errors.extend(row_errors)
                continue

            assert isinstance(raw_label, str)
            assert isinstance(raw_take, str)
            assert landmarks is not None
            records.append(
                DatasetRecord(
                    label=raw_label,
                    take=raw_take,
                    landmarks=landmarks,
                    hand=hand,
                    source=manifest_path,
                    line_number=line_number,
                )
            )

    return total, records, errors


def validate_dataset(
    dataset_path: Path,
    *,
    allowed_labels: Sequence[str] | None = None,
    min_takes_per_label: int = 2,
) -> tuple[ValidationReport, list[DatasetRecord]]:
    """Validate a dataset file or directory and return the report and valid records."""
    if min_takes_per_label < 1:
        raise ValueError("min_takes_per_label must be at least 1")
    dataset_format, manifest_files = discover_dataset_files(dataset_path)
    allowed_set = set(allowed_labels) if allowed_labels else None

    total_records = 0
    valid_records: list[DatasetRecord] = []
    errors: list[str] = []
    warnings: list[str] = []

    for manifest_path in manifest_files:
        file_total, file_records, file_errors = _validate_manifest_file(
            manifest_path, dataset_format, dataset_path, allowed_set
        )
        total_records += file_total
        valid_records.extend(file_records)
        errors.extend(file_errors)

    if total_records == 0:
        errors.append(f"Dataset contains no records: {dataset_path}")

    take_labels: dict[str, str] = {}
    take_hands: dict[str, str] = {}
    take_sources: dict[str, Path] = {}
    reported_duplicate_sources: set[tuple[str, Path]] = set()
    takes_by_label: dict[str, set[str]] = defaultdict(set)
    takes_by_label_hand: dict[tuple[str, str], set[str]] = defaultdict(set)
    label_counts: Counter[str] = Counter()
    hand_counts: Counter[str] = Counter()

    for record in valid_records:
        if dataset_format == "image-samples" and record.source is not None:
            prev_source = take_sources.setdefault(record.take, record.source)
            if (
                prev_source != record.source
                and (record.take, record.source) not in reported_duplicate_sources
            ):
                reported_duplicate_sources.add((record.take, record.source))
                errors.append(
                    f"Take {record.take!r} is duplicated across manifests: "
                    f"{prev_source} and {record.source}"
                )
        prev_label = take_labels.setdefault(record.take, record.label)
        if prev_label != record.label:
            errors.append(
                f"Take {record.take!r} contains multiple labels: {prev_label!r} and {record.label!r}"
            )
        if record.hand is not None:
            prev_hand = take_hands.setdefault(record.take, record.hand)
            if prev_hand != record.hand:
                errors.append(
                    f"Take {record.take!r} contains multiple hands: {prev_hand!r} and {record.hand!r}"
                )
            hand_counts[record.hand] += 1
            takes_by_label_hand[(record.label, record.hand)].add(record.take)

        takes_by_label[record.label].add(record.take)
        label_counts[record.label] += 1

    labels = sorted(label_counts)
    take_counts = {label: len(takes_by_label[label]) for label in labels}

    if valid_records:
        for label in labels:
            if take_counts[label] < min_takes_per_label:
                warnings.append(
                    f"Label {label!r} has {take_counts[label]} take(s); "
                    f"at least {min_takes_per_label} required for take-disjoint splitting"
                )
        if len(labels) >= 2:
            min_samples = min(label_counts.values())
            max_samples = max(label_counts.values())
            if min_samples > 0 and max_samples > 2 * min_samples:
                warnings.append(
                    f"Class sample imbalance detected (min={min_samples}, max={max_samples})"
                )
            min_takes = min(take_counts.values())
            max_takes = max(take_counts.values())
            if min_takes > 0 and max_takes > 2 * min_takes:
                warnings.append(f"Take count imbalance detected (min={min_takes}, max={max_takes})")
        if NO_CHORD not in label_counts:
            warnings.append(f"Neutral {NO_CHORD!r} class is missing from dataset")
        if hand_counts:
            if len(hand_counts) < 2:
                present = ", ".join(sorted(hand_counts))
                warnings.append(f"Only one anatomical hand present in dataset: {present}")
            for (label, hand), takes in sorted(takes_by_label_hand.items()):
                if len(takes) < min_takes_per_label:
                    warnings.append(
                        f"Label {label!r} ({hand} hand) has {len(takes)} take(s); "
                        f"at least {min_takes_per_label} recommended"
                    )

    report = ValidationReport(
        dataset_path=str(dataset_path),
        dataset_format=dataset_format,
        valid=len(errors) == 0,
        total_records=total_records,
        valid_records=len(valid_records),
        labels=labels,
        label_counts={label: label_counts[label] for label in labels},
        take_counts=take_counts,
        hand_counts=dict(sorted(hand_counts.items())),
        errors=errors,
        warnings=warnings,
    )
    return report, valid_records


def format_report_summary(report: ValidationReport) -> str:
    """Format a human-readable summary of dataset validation."""
    status = "VALID" if report.valid else "INVALID"
    lines = [
        f"Dataset validation: {status}",
        f"Path: {report.dataset_path} ({report.dataset_format})",
        f"Records: {report.valid_records}/{report.total_records} valid",
        f"Labels ({len(report.labels)}): {', '.join(report.labels) or 'none'}",
    ]
    if report.label_counts:
        lines.append("Class & take breakdown:")
        for label in report.labels:
            lines.append(
                f"  - {label}: {report.label_counts[label]} sample(s), "
                f"{report.take_counts[label]} take(s)"
            )
    if report.hand_counts:
        hands_summary = ", ".join(f"{hand}={count}" for hand, count in report.hand_counts.items())
        lines.append(f"Hands: {hands_summary}")
    if report.warnings:
        lines.append(f"Warnings ({len(report.warnings)}):")
        lines.extend(f"  ! {warning}" for warning in report.warnings)
    if report.errors:
        lines.append(f"Errors ({len(report.errors)}):")
        lines.extend(f"  x {error}" for error in report.errors)
    return "\n".join(lines)


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure CLI arguments for `msh data validate`."""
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
    subparser.add_argument(
        "--min-takes-per-label",
        type=int,
        default=2,
        help="Minimum independent takes per label before warning (default: 2).",
    )
    subparser.add_argument(
        "--json",
        action="store_true",
        help="Print the validation report as JSON.",
    )
    subparser.add_argument(
        "--report",
        nargs="?",
        const=DEFAULT_VALIDATION_REPORT,
        type=Path,
        help="Write JSON validation report inside the workspace (default: artifacts/reports/validation_report.json).",
    )
    subparser.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    try:
        dataset_path = resolve_input_dataset(args.dataset, args.dataset_flag)
        expected_labels = resolve_expected_labels(args.labels, getattr(args, "gestures", None))
        report_path = resolve_workspace_path(args.report) if args.report is not None else None
        if report_path is not None:
            if report_path.exists() and report_path.is_dir():
                raise ValueError(f"Report path must be a file, not a directory: {report_path}")
            if dataset_path.exists():
                resolved_ds = dataset_path.resolve()
                if report_path == resolved_ds or (
                    dataset_path.is_dir() and report_path.is_relative_to(resolved_ds)
                ):
                    raise ValueError(
                        "Report path must not overwrite or reside inside the input dataset"
                    )
        report, _ = validate_dataset(
            dataset_path,
            allowed_labels=expected_labels,
            min_takes_per_label=args.min_takes_per_label,
        )
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    else:
        print(format_report_summary(report))
        if report_path is not None:
            print(f"Report written to: {report_path}")

    return 0 if report.valid else 1
