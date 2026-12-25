"""Store labeled hand landmarks and split independent capture takes."""

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from music_hands.chords import LABELS
from music_hands.classifier import extract_features
from music_hands.core.workspace import workspace_output
from music_hands.gestures import Point


@dataclass(frozen=True)
class Sample:
    label: str
    take: str
    landmarks: tuple[Point, ...]


def append_take(
    path: Path,
    label: str,
    take: str,
    frames: Sequence[Sequence[Point]],
    labels: Sequence[str] = LABELS,
) -> None:
    if label not in labels or not take or not frames:
        raise ValueError("A capture take must have a known label, identifier and frames")
    if any(extract_features(frame) is None for frame in frames):
        raise ValueError("Capture contains invalid hand landmarks")
    path = workspace_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        json.dumps({"label": label, "take": take, "landmarks": frame}, allow_nan=False)
        for frame in frames
    ]
    with path.open("a", encoding="utf-8") as file:
        file.write("\n".join(rows) + "\n")


def load_samples(path: Path, labels: Sequence[str] = LABELS) -> list[Sample]:
    if path.is_dir():
        manifests = sorted(path.glob("take-*/samples.jsonl"))
        if not manifests:
            raise ValueError(f"No saved capture takes in {path}")
        return [sample for manifest in manifests for sample in load_samples(manifest, labels)]
    samples = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected JSON object")
                label, take = row["label"], row["take"]
                if label not in labels:
                    raise ValueError(f"Unexpected gesture label {label!r}")
                raw_landmarks = row["landmarks"]
                if not isinstance(raw_landmarks, list):
                    raise ValueError("Expected landmarks list")
                points = tuple(
                    tuple(float(value) for value in point) if isinstance(point, list) else ()
                    for point in raw_landmarks
                )
                if (
                    not isinstance(take, str)
                    or not take
                    or any(len(point) != 3 for point in points)
                    or extract_features(points) is None
                ):
                    raise ValueError("Invalid sample")
                samples.append(Sample(label, take, points))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid dataset record at {path}:{line_number}: {error}"
                ) from error
    return samples


def split_by_take(
    samples: Sequence[Sample],
    validation_fraction: float = 0.2,
    seed: int = 42,
    labels: Sequence[str] = LABELS,
) -> tuple[list[Sample], list[Sample]]:
    """Hold out whole takes for each chord to prevent adjacent-frame leakage."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    take_labels = {}
    takes_by_label = defaultdict(set)
    for sample in samples:
        if sample.label not in labels:
            raise ValueError(f"Unknown gesture label {sample.label!r}")
        if take_labels.setdefault(sample.take, sample.label) != sample.label:
            raise ValueError(f"Take {sample.take} contains multiple labels")
        takes_by_label[sample.label].add(sample.take)
    rng = random.Random(seed)
    held_out = set()
    for label in labels:
        takes = sorted(takes_by_label[label])
        if len(takes) < 2:
            raise ValueError(f"Collect at least two independent takes for label {label!r}")
        rng.shuffle(takes)
        count = min(len(takes) - 1, max(1, round(len(takes) * validation_fraction)))
        held_out.update(takes[:count])
    train = [sample for sample in samples if sample.take not in held_out]
    validation = [sample for sample in samples if sample.take in held_out]
    return train, validation
