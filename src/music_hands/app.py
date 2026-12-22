"""Capture a live camera feed and display recognized chords."""

import argparse
from pathlib import Path

from music_hands.chords import (
    CHORDS,
    DEFAULT_MAPPING,
    GESTURES_BY_LABEL,
    NO_CHORD,
    Chord,
    load_mapping,
)
from music_hands.classifier import ChordClassifier
from music_hands.gestures import GestureStabilizer, recognize_pinch

WINDOW = "Music Hands - Chord Recognition"


def run(
    camera_index: int,
    model: Path,
    threshold: float,
    stable_ms: int,
    classifier: ChordClassifier | None = None,
    min_confidence: float = 0.65,
    mapping: dict[str, Chord] | None = None,
) -> None:
    from music_hands.camera import open_hand_camera, show_frame

    mapping = DEFAULT_MAPPING if mapping is None else mapping
    stabilizer = GestureStabilizer[str](stable_ms)
    previous_label: str | None = None
    labels = classifier.labels if classifier else tuple(DEFAULT_MAPPING)
    legend = "  |  ".join(
        f"{label}: {mapping[label].name if label in mapping else 'unmapped'}"
        for label in labels
        if label != NO_CHORD
    )
    with open_hand_camera(camera_index, model) as frames:
        for frame in frames:
            mode = "Learned classifier" if classifier else "Geometry baseline"
            if frame.points:
                if classifier:
                    prediction = classifier.predict(frame.points, min_confidence)
                    candidate = prediction.label if prediction.label != NO_CHORD else None
                    mode += f" ({prediction.confidence:.0%})"
                else:
                    gesture = recognize_pinch(frame.points, threshold)
                    candidate = CHORDS[gesture].name if gesture else None
                label = stabilizer.update(candidate, frame.timestamp)
            else:
                stabilizer.reset()
                label = None

            chord = mapping.get(label) if label is not None else None
            chord_text = f"{chord.name}  {' '.join(chord.notes)}" if chord else "None"
            gesture = GESTURES_BY_LABEL.get(label) if label is not None else None
            gesture_text = gesture.value if gesture else (label or "None")
            if label != previous_label:
                print(f"Gesture: {gesture_text} | Chord: {chord_text}", flush=True)
                previous_label = label
            status = "Hand detected" if frame.points else "Show one hand to the camera"
            lines = (
                f"{status} | {mode}",
                f"Gesture: {gesture_text}",
                f"Chord: {chord_text}",
                legend,
                "Q / Esc: quit",
            )
            if show_frame(WINDOW, frame.image, lines) in (None, ord("q"), 27):
                break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--classifier", type=Path, help="Trained chord classifier JSON file")
    parser.add_argument("--mapping", type=Path, help="JSON mapping of gesture names to chords")
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--pinch-threshold", type=float, default=0.25)
    parser.add_argument("--stable-ms", type=int, default=120)
    args = parser.parse_args()
    if not 0 < args.pinch_threshold <= 1:
        parser.error("--pinch-threshold must be greater than 0 and at most 1")
    if not 0 < args.min_confidence <= 1:
        parser.error("--min-confidence must be greater than 0 and at most 1")
    if args.stable_ms < 0:
        parser.error("--stable-ms must be nonnegative")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}. See README.md for setup instructions.")
    try:
        classifier = ChordClassifier.load(args.classifier) if args.classifier else None
        mapping = (
            load_mapping(args.mapping, classifier.labels if classifier else tuple(DEFAULT_MAPPING))
            if args.mapping
            else None
        )
        run(
            args.camera,
            args.model,
            args.pinch_threshold,
            args.stable_ms,
            classifier,
            args.min_confidence,
            mapping,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
