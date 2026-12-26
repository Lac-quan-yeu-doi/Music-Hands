"""Extract hand-pose features and run a trained chord classifier."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import dist, isfinite
from pathlib import Path

import numpy as np

from music_hands.chords import GESTURES_BY_LABEL, NO_CHORD
from music_hands.core.workspace import workspace_output
from music_hands.gestures import Gesture, Point, palm_scale

FEATURE_PAIRS = tuple(combinations(range(21), 2))
FEATURE_VERSION = "palm-normalized-pairwise-distances-v1"


def extract_features(landmarks: Sequence[Point]) -> tuple[float, ...] | None:
    """Use 3D landmark distances, invariant to scale, orientation and reflection."""
    if any(len(point) != 3 for point in landmarks):
        return None
    size = palm_scale(landmarks)
    if size is None:
        return None
    features = tuple(dist(landmarks[a], landmarks[b]) / size for a, b in FEATURE_PAIRS)
    return features if all(isfinite(value) for value in features) else None


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float

    @property
    def gesture(self) -> Gesture | None:
        return GESTURES_BY_LABEL.get(self.label)


@dataclass(frozen=True)
class ChordClassifier:
    labels: tuple[str, ...]
    weights: np.ndarray
    intercepts: np.ndarray

    def predict(self, landmarks: Sequence[Point], min_confidence: float = 0.65) -> Prediction:
        features = extract_features(landmarks)
        if features is None:
            return Prediction(NO_CHORD, 0.0)
        return self.predict_features(features, min_confidence)

    def predict_features(
        self, features: Sequence[float], min_confidence: float = 0.65
    ) -> Prediction:
        """Predict from a validated feature vector."""
        scores = self.weights @ np.asarray(features) + self.intercepts
        probabilities = np.exp(scores - scores.max())
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        confidence = float(probabilities[index])
        label = self.labels[index] if confidence >= min_confidence else NO_CHORD
        return Prediction(label, confidence)

    def save(self, path: Path) -> None:
        path = workspace_output(path)
        payload = {
            "feature_version": FEATURE_VERSION,
            "labels": self.labels,
            "weights": self.weights.tolist(),
            "intercepts": self.intercepts.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ChordClassifier":
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict) or not isinstance(payload["labels"], list):
                raise ValueError("Expected classifier JSON object with a labels list")
            labels = tuple(payload["labels"])
            weights = np.asarray(payload["weights"], dtype=float)
            intercepts = np.asarray(payload["intercepts"], dtype=float)
            shape = (len(labels), len(FEATURE_PAIRS))
            if (
                payload["feature_version"] != FEATURE_VERSION
                or len(labels) < 2
                or any(not isinstance(label, str) or not label.strip() for label in labels)
                or len(set(labels)) != len(labels)
                or NO_CHORD not in labels
                or weights.shape != shape
                or intercepts.shape != (len(labels),)
                or not np.isfinite(weights).all()
                or not np.isfinite(intercepts).all()
            ):
                raise ValueError("Incompatible classifier features or labels")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid chord classifier: {path}") from error
        return cls(labels, weights, intercepts)
