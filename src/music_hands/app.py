"""Capture a live camera feed and display recognized chords."""

import argparse
from pathlib import Path

from music_hands.chords import CHORDS, chord_for_gesture
from music_hands.classifier import ChordClassifier
from music_hands.gestures import Gesture, GestureStabilizer, recognize_pinch

WINDOW = "Music Hands - Chord Recognition"


def run(
    camera_index: int,
    model: Path,
    threshold: float,
    stable_ms: int,
    classifier: ChordClassifier | None = None,
    min_confidence: float = 0.65,
) -> None:
    from music_hands.camera import open_hand_camera, show_frame

    stabilizer = GestureStabilizer(stable_ms)
    previous_gesture: Gesture | None = None
    legend = "  |  ".join(f"{g.value.split()[0]}: {c.name}" for g, c in CHORDS.items())
    with open_hand_camera(camera_index, model) as frames:
        for frame in frames:
            mode = "Learned classifier" if classifier else "Geometry baseline"
            if frame.points:
                if classifier:
                    prediction = classifier.predict(frame.points, min_confidence)
                    candidate = prediction.gesture
                    mode += f" ({prediction.confidence:.0%})"
                else:
                    candidate = recognize_pinch(frame.points, threshold)
                gesture = stabilizer.update(candidate, frame.timestamp)
            else:
                stabilizer.reset()
                gesture = None

            chord = chord_for_gesture(gesture)
            chord_text = f"{chord.name}  {' '.join(chord.notes)}" if chord else "None"
            if gesture != previous_gesture:
                print(f"Chord: {chord_text}", flush=True)
                previous_gesture = gesture
            status = "Hand detected" if frame.points else "Show one hand to the camera"
            lines = (
                f"{status} | {mode}",
                f"Gesture: {gesture.value if gesture else 'None'}",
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
        run(
            args.camera,
            args.model,
            args.pinch_threshold,
            args.stable_ms,
            classifier,
            args.min_confidence,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
