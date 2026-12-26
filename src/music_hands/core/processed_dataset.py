"""Read versioned feature datasets and validate their capture-take splits."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from math import isfinite
from pathlib import Path

from music_hands.chords import NO_CHORD
from music_hands.classifier import FEATURE_PAIRS, FEATURE_VERSION


@dataclass(frozen=True)
class FeatureSample:
    label: str
    take: str
    features: tuple[float, ...]


def _read_rows(rows: Iterable[object]) -> list[FeatureSample]:
    samples = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a processed sample object")
        label, take, features = row.get("label"), row.get("take"), row.get("features")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Processed samples must have a label")
        if not isinstance(take, str) or not take.strip():
            raise ValueError("Processed samples must have a take identifier")
        try:
            valid_features = (
                isinstance(features, list)
                and len(features) == len(FEATURE_PAIRS)
                and all(type(value) in (int, float) and isfinite(value) for value in features)
            )
        except OverflowError:
            valid_features = False
        if not valid_features:
            raise ValueError(f"Invalid processed features for take {take!r}")
        samples.append(FeatureSample(label, take, tuple(features)))
    return samples


@dataclass(frozen=True)
class ProcessedDataset:
    training: list[FeatureSample]
    validation: list[FeatureSample]
    labels: tuple[str, ...]
    seed: int | None = None
    validation_fraction: float | None = None


def load_processed_dataset(path: Path) -> ProcessedDataset | None:
    """Load preprocessing JSON or JSONL, or return None for raw landmarks."""
    if path.is_dir():
        return None
    with path.open(encoding="utf-8-sig") as file:
        first = next((line for line in file if line.strip()), "")
        if not first:
            return None
        if first.strip() == "{":
            document = json.loads(first + file.read())
        else:
            try:
                document = json.loads(first)
            except json.JSONDecodeError:
                return None  # The raw loader reports the offending line.
        if not isinstance(document, dict):
            return None
        if "train" in document or "val" in document:
            if document.get("feature_version") != FEATURE_VERSION:
                raise ValueError("Incompatible processed dataset feature version")
            if document.get("num_features") != len(FEATURE_PAIRS):
                raise ValueError("Invalid processed dataset feature count")
            train_rows, val_rows = document.get("train"), document.get("val")
            labels = document.get("labels")
            if not all(isinstance(value, list) for value in (train_rows, val_rows, labels)):
                raise ValueError("Expected processed dataset splits and a labels list")
            seed, fraction = document.get("seed"), document.get("validation_fraction")
            if type(seed) is not int or type(fraction) not in (int, float) or not 0 < fraction < 1:
                raise ValueError("Invalid processed dataset split settings")
            dataset = ProcessedDataset(
                _read_rows(train_rows), _read_rows(val_rows), tuple(labels), seed, fraction
            )
        elif "features" in document or "split" in document:
            splits: dict[str, list[object]] = {"train": [], "val": []}
            for line in chain((first,), file):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("feature_version") != FEATURE_VERSION:
                    raise ValueError("Incompatible processed dataset feature version")
                split = row.get("split")
                if not isinstance(split, str) or split not in splits:
                    raise ValueError("Processed rows must belong to a train or val split")
                splits[split].append(row)
            training, validation = _read_rows(splits["train"]), _read_rows(splits["val"])
            dataset = ProcessedDataset(
                training, validation, tuple(sorted({sample.label for sample in training}))
            )
        else:
            return None

    if any(not isinstance(label, str) for label in dataset.labels):
        raise ValueError("Processed dataset labels must be strings")
    labels = set(dataset.labels)
    if NO_CHORD not in labels or len(labels) < 2 or len(labels) != len(dataset.labels):
        raise ValueError("Processed dataset must have unique gesture labels including 'none'")
    take_labels: dict[str, str] = {}
    for split in (dataset.training, dataset.validation):
        if {sample.label for sample in split} != labels:
            raise ValueError("Each processed split must include every gesture label")
        for sample in split:
            if take_labels.setdefault(sample.take, sample.label) != sample.label:
                raise ValueError(f"Take {sample.take!r} contains multiple labels")
    if {sample.take for sample in dataset.training} & {
        sample.take for sample in dataset.validation
    }:
        raise ValueError("Processed training and validation takes must be disjoint")
    return dataset
