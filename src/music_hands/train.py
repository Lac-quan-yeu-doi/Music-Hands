"""Train and evaluate a chord classifier on independently captured takes."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from music_hands.chords import CHORDS, LABELS, NO_CHORD
from music_hands.classifier import ChordClassifier, extract_features
from music_hands.collect import DEFAULT_DATASET, gesture_labels
from music_hands.core.processed_dataset import FeatureSample, ProcessedDataset
from music_hands.core.workspace import ARTIFACTS, WORKSPACE_ROOT, workspace_output
from music_hands.dataset import Sample, load_samples, split_by_take
from music_hands.gestures import recognize_pinch

DEFAULT_CLASSIFIER = ARTIFACTS / "chord_classifier.json"
DEFAULT_REPORT = ARTIFACTS / "chord_training_report.json"


def fit_classifier(samples: Sequence[Sample], labels: Sequence[str] = LABELS) -> ChordClassifier:
    features = []
    for sample in samples:
        vector = extract_features(sample.landmarks)
        if vector is None:
            raise ValueError("Training data contains invalid hand landmarks")
        features.append(vector)
    return _fit_features(features, [sample.label for sample in samples], labels)


def _fit_features(
    features: Sequence[Sequence[float]], labels: Sequence[str], classes: Sequence[str]
) -> ChordClassifier:
    if set(labels) != set(classes):
        raise ValueError("Training data must include every gesture and the none label")
    x = np.asarray(features)
    scaler = StandardScaler().fit(x)
    estimator = LogisticRegression(max_iter=1000, class_weight="balanced")
    estimator.fit(scaler.transform(x), labels)

    # Fold feature scaling into the coefficients for portable JSON inference.
    weights = estimator.coef_ / scaler.scale_
    intercepts = estimator.intercept_ - weights @ scaler.mean_
    if len(estimator.classes_) == 2:
        # Binary logistic regression stores the log odds of the second class.
        weights = np.vstack((np.zeros_like(weights), weights))
        intercepts = np.concatenate(([0.0], intercepts))
    return ChordClassifier(tuple(estimator.classes_), weights, intercepts)


def evaluate(labels: list[str], predicted: list[str], classes: Sequence[str] = LABELS) -> dict:
    return {
        "accuracy": accuracy_score(labels, predicted),
        "macro_f1": f1_score(labels, predicted, labels=classes, average="macro", zero_division=0),
        "per_label": classification_report(
            labels, predicted, labels=classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=classes).tolist(),
    }


def train_and_evaluate(
    samples: Sequence[Sample],
    validation_fraction: float = 0.2,
    seed: int = 42,
    min_confidence: float = 0.65,
    classes: Sequence[str] = LABELS,
) -> tuple[ChordClassifier, dict]:
    training, validation = split_by_take(samples, validation_fraction, seed, classes)
    classifier = fit_classifier(training, classes)
    labels = [sample.label for sample in validation]
    learned = [classifier.predict(sample.landmarks, min_confidence).label for sample in validation]
    baseline_metrics = None
    if set(classes) == set(LABELS):
        baseline = []
        for sample in validation:
            gesture = recognize_pinch(sample.landmarks)
            baseline.append(CHORDS[gesture].name if gesture is not None else NO_CHORD)
        baseline_metrics = evaluate(labels, baseline, classes)
    report = _split_report(training, validation, seed, validation_fraction) | {
        "labels": classes,
        "min_confidence": min_confidence,
        "classifier": evaluate(labels, learned, classes),
        "geometry_baseline": baseline_metrics,
    }
    return classifier, report


def train_processed(
    dataset: ProcessedDataset, min_confidence: float
) -> tuple[ChordClassifier, dict]:
    """Fit using the preprocessing split and score its held-out feature vectors."""
    training, validation = dataset.training, dataset.validation
    classes = dataset.labels
    classifier = _fit_features(
        [sample.features for sample in training], [sample.label for sample in training], classes
    )
    predicted = [
        classifier.predict_features(sample.features, min_confidence).label for sample in validation
    ]
    report = _split_report(training, validation, dataset.seed, dataset.validation_fraction) | {
        "labels": classes,
        "min_confidence": min_confidence,
        "classifier": evaluate([sample.label for sample in validation], predicted, classes),
        "geometry_baseline": None,
    }
    return classifier, report


def _split_report(
    training: Sequence[Sample | FeatureSample],
    validation: Sequence[Sample | FeatureSample],
    seed: int | None,
    validation_fraction: float | None,
) -> dict:
    return {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "training_samples": len(training),
        "validation_samples": len(validation),
        "training_takes": sorted({sample.take for sample in training}),
        "validation_takes": sorted({sample.take for sample in validation}),
        "training_label_counts": dict(Counter(sample.label for sample in training)),
        "validation_label_counts": dict(Counter(sample.label for sample in validation)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLASSIFIER)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument(
        "--gestures", nargs="+", help="Same custom gesture names used for collection"
    )
    args = parser.parse_args()
    if not 0 < args.min_confidence <= 1:
        parser.error("--min-confidence must be greater than 0 and at most 1")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be greater than 0 and less than 1")
    try:
        if not args.dataset.exists() and not args.dataset.is_absolute():
            candidate = WORKSPACE_ROOT / args.dataset
            if candidate.exists():
                args.dataset = candidate
        args.output = workspace_output(args.output)
        args.report = workspace_output(args.report)
        if len({args.dataset.resolve(), args.output, args.report}) != 3:
            parser.error("Dataset, classifier and report paths must be different")
        labels = gesture_labels(args.gestures)
        classifier, report = train_and_evaluate(
            load_samples(args.dataset, labels),
            args.validation_fraction,
            args.seed,
            args.min_confidence,
            labels,
        )
        classifier.save(args.output)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Learned classifier macro F1: {report['classifier']['macro_f1']:.3f}")
    if report["geometry_baseline"] is not None:
        print(f"Geometry baseline macro F1: {report['geometry_baseline']['macro_f1']:.3f}")
    print(f"Classifier saved to {args.output}")
    print(f"Report saved to {args.report}")


if __name__ == "__main__":
    main()
