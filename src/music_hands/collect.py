"""Record manually labeled hand-landmark examples from a webcam."""

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from music_hands.chords import LABELS, NO_CHORD
from music_hands.classifier import extract_features
from music_hands.core.workspace import ARTIFACTS, WORKSPACE_ROOT, workspace_output
from music_hands.dataset import append_take, load_samples
from music_hands.gestures import Point

DEFAULT_DATASET = ARTIFACTS / "gesture_samples.jsonl"
WINDOW = "Music Hands - Collect Training Examples"


def gesture_labels(gestures: Sequence[str] | None) -> tuple[str, ...]:
    if gestures is None:
        return LABELS
    if (
        not 1 <= len(gestures) <= 9
        or any(not name.strip() or name != name.strip() or name == NO_CHORD for name in gestures)
        or len(set(gestures)) != len(gestures)
    ):
        raise ValueError("Provide 1–9 unique gesture names, excluding the reserved 'none' label")
    return (*gestures, NO_CHORD)


def collect(
    camera_index: int,
    model: Path,
    dataset: Path,
    samples_per_take: int,
    labels: Sequence[str] = LABELS,
    *,
    mirror_input: bool = False,
) -> None:
    from music_hands.camera import open_hand_camera, show_frame

    dataset = workspace_output(dataset)
    samples = load_samples(dataset, labels) if dataset.exists() else []
    counts = Counter(sample.label for sample in samples)
    take_counts = Counter(label for label, _ in {(sample.label, sample.take) for sample in samples})
    key_labels = {ord(str(index)): name for index, name in enumerate(labels[:-1], start=1)}
    key_labels[ord("0")] = NO_CHORD
    label = NO_CHORD
    recording: list[tuple[Point, ...]] | None = None
    next_sample_ms = 0
    message = "Select a label, form the pose, then press Space"
    camera_kwargs = {"mirror_input": True} if mirror_input else {}
    with open_hand_camera(camera_index, model, **camera_kwargs) as frames:
        for frame in frames:
            if (
                recording is not None
                and frame.timestamp >= next_sample_ms
                and extract_features(frame.points) is not None
            ):
                recording.append(frame.points)
                next_sample_ms = frame.timestamp + 100
                if len(recording) == samples_per_take:
                    append_take(dataset, label, uuid4().hex, recording, labels)
                    counts[label] += len(recording)
                    take_counts[label] += 1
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
            lines = (
                f"Label: {label} | {'Hand detected' if frame.points else 'Show one hand'}",
                "Space: start a take | X: cancel | Q: quit",
                progress,
                *(
                    f"{chr(key)}: {name} | {take_counts[name]} takes, {counts[name]} samples"
                    for key, name in key_labels.items()
                ),
            )
            key = show_frame(WINDOW, frame.image, lines)
            if key is not None and ord("A") <= key <= ord("Z"):
                key += 32
            if key in (None, ord("q"), 27):
                break
            if key == ord("x"):
                recording = None
                message = "Take canceled"
            elif recording is None and key in key_labels:
                label = key_labels[key]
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
    parser.add_argument("--gestures", nargs="+", help="Custom gesture names; key 0 is always none")
    parser.add_argument(
        "--mirror-input",
        action="store_true",
        help="Use if your webcam already mirrors the raw video feed",
    )
    args = parser.parse_args()
    if args.samples_per_take < 1:
        parser.error("--samples-per-take must be positive")
    if not args.model.is_file() and not args.model.is_absolute():
        candidate = WORKSPACE_ROOT / args.model
        if candidate.is_file():
            args.model = candidate
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    try:
        collect(
            args.camera,
            args.model,
            args.dataset,
            args.samples_per_take,
            gesture_labels(args.gestures),
            mirror_input=args.mirror_input,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
