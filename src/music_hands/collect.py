"""Record manually labeled hand-landmark examples from a webcam."""

import argparse
from collections import Counter
from pathlib import Path
from uuid import uuid4

from music_hands.chords import LABELS, NO_CHORD
from music_hands.classifier import extract_features
from music_hands.dataset import append_take, load_samples
from music_hands.gestures import Point

DEFAULT_DATASET = Path("../artifacts/gesture_samples.jsonl")
KEY_LABELS = dict(zip(map(ord, "12340"), LABELS, strict=True))
WINDOW = "Music Hands - Collect Training Examples"


def collect(camera_index: int, model: Path, dataset: Path, samples_per_take: int) -> None:
    from music_hands.camera import open_hand_camera, show_frame

    counts = (
        Counter(sample.label for sample in load_samples(dataset)) if dataset.exists() else Counter()
    )
    label = NO_CHORD
    recording: list[tuple[Point, ...]] | None = None
    next_sample_ms = 0
    message = "Select a label, form the pose, then press Space"
    with open_hand_camera(camera_index, model) as frames:
        for frame in frames:
            if (
                recording is not None
                and frame.timestamp >= next_sample_ms
                and extract_features(frame.points) is not None
            ):
                recording.append(frame.points)
                next_sample_ms = frame.timestamp + 100
                if len(recording) == samples_per_take:
                    append_take(dataset, label, uuid4().hex, recording)
                    counts[label] += len(recording)
                    message = (
                        f"Saved {len(recording)} examples of {label}. Change pose for next take."
                    )
                    print(message, flush=True)
                    recording = None

            progress = (
                f"Recording {len(recording)}/{samples_per_take}"
                if recording is not None
                else message
            )
            totals = " | ".join(f"{name}: {counts[name]}" for name in LABELS)
            lines = (
                f"Label: {label} | {'Hand detected' if frame.points else 'Show one hand'}",
                "1: C  2: G  3: Am  4: F  0: none",
                "Space: start a take | X: cancel | Q: quit",
                progress,
                totals,
            )
            key = show_frame(WINDOW, frame.image, lines)
            if key in (None, ord("q"), 27):
                break
            if key == ord("x"):
                recording = None
                message = "Take canceled"
            elif recording is None and key in KEY_LABELS:
                label = KEY_LABELS[key]
                message = "Form the pose and press Space"
            elif recording is None and key == ord(" "):
                recording = []
                next_sample_ms = frame.timestamp + 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--samples-per-take", type=int, default=30)
    args = parser.parse_args()
    if args.samples_per_take < 1:
        parser.error("--samples-per-take must be positive")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    try:
        collect(args.camera, args.model, args.dataset, args.samples_per_take)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
