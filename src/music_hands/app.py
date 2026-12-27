"""Capture a live camera feed and display recognized chords."""

import argparse
from collections.abc import Callable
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
from music_hands.core.chords import (
    DEFAULT_TWO_HAND_MAPPING,
    TwoHandMapping,
    load_two_hand_mapping,
)
from music_hands.core.display import (
    BeatBarStatus,
    HandDisplayStatus,
    format_beat_bar_line,
    format_per_hand_lines,
)
from music_hands.core.two_hand import TwoHandRecognizer
from music_hands.core.workspace import WORKSPACE_ROOT
from music_hands.gestures import GestureStabilizer, recognize_pinch

WINDOW = "Music Hands - Chord Recognition"


def format_legend_lines(
    labels: tuple[str, ...], mapping: dict[str, Chord], per_line: int = 4
) -> tuple[str, ...]:
    """Wrap gesture-to-chord legend entries so 9-pose mappings fit standard frames."""
    items = [
        f"{label}: {mapping[label].name if label in mapping else 'unmapped'}"
        for label in labels
        if label != NO_CHORD
    ]
    return tuple(
        "  |  ".join(items[index : index + per_line]) for index in range(0, len(items), per_line)
    )


def run(
    camera_index: int,
    model: Path,
    threshold: float,
    stable_ms: int,
    classifier: ChordClassifier | None = None,
    min_confidence: float = 0.65,
    mapping: dict[str, Chord] | None = None,
    *,
    mirror_input: bool = False,
    on_chord: Callable[[Chord | None, int], None] | None = None,
    beat_status_provider: Callable[[int], BeatBarStatus | None] | None = None,
) -> None:
    from music_hands.camera import open_hand_camera, show_frame

    mapping = DEFAULT_MAPPING if mapping is None else mapping
    stabilizer = GestureStabilizer[str](stable_ms)
    previous_label: str | None = None
    previous_chord: Chord | None = None
    labels = classifier.labels if classifier else tuple(DEFAULT_MAPPING)
    legend_lines = format_legend_lines(labels, mapping)
    camera_kwargs = {"mirror_input": True} if mirror_input else {}
    if on_chord is not None:
        camera_kwargs["reject_multiple"] = True
    with open_hand_camera(camera_index, model, **camera_kwargs) as frames:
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
                handedness = getattr(frame, "handedness", None) or "Right"
                is_stable = label is not None and label == candidate
                active_status = HandDisplayStatus(
                    handedness,
                    pose=label or candidate,
                    is_stable=is_stable,
                    present=True,
                )
                if handedness.lower() == "left":
                    left_status = active_status
                    right_status = HandDisplayStatus("Right", present=False)
                else:
                    left_status = HandDisplayStatus("Left", present=False)
                    right_status = active_status
            else:
                stabilizer.reset()
                label = None
                left_status = HandDisplayStatus("Left", present=False)
                right_status = HandDisplayStatus("Right", present=False)

            chord = mapping.get(label) if label is not None else None
            if on_chord is not None and chord != previous_chord:
                on_chord(chord, frame.timestamp)
                previous_chord = chord
            chord_text = f"{chord.name}  {' '.join(chord.notes)}" if chord else "None"
            gesture = GESTURES_BY_LABEL.get(label) if label is not None else None
            gesture_text = gesture.value if gesture else (label or "None")
            if label != previous_label:
                print(f"Gesture: {gesture_text} | Chord: {chord_text}", flush=True)
                previous_label = label
            status = "Hand detected" if frame.points else "Show one hand to the camera"
            per_hand_lines = format_per_hand_lines(left_status, right_status)
            beat_status = (
                beat_status_provider(frame.timestamp) if beat_status_provider is not None else None
            )
            beat_lines = (format_beat_bar_line(beat_status),) if beat_status is not None else ()
            lines = (
                f"{status} | {mode}",
                *beat_lines,
                *per_hand_lines,
                f"Gesture: {gesture_text}",
                f"Chord: {chord_text}",
                *legend_lines,
                "Q / Esc: quit",
            )
            key = show_frame(WINDOW, frame.image, lines)
            if key is not None and ord("A") <= key <= ord("Z"):
                key += 32
            if key in (None, ord("q"), 27):
                break


def run_two_hand(
    camera_index: int,
    model: Path,
    threshold: float,
    stable_ms: int,
    classifier: ChordClassifier | None = None,
    min_confidence: float = 0.65,
    mapping: TwoHandMapping | None = None,
    *,
    mirror_input: bool = False,
    beat_status_provider: Callable[[int], BeatBarStatus | None] | None = None,
) -> None:
    """Run live two-hand chord recognition and display."""
    from music_hands.camera import open_two_hand_camera, show_frame

    active_mapping = DEFAULT_TWO_HAND_MAPPING if mapping is None else mapping
    recognizer = TwoHandRecognizer(
        mapping=active_mapping,
        classifier=classifier,
        min_confidence=min_confidence,
        pinch_threshold=threshold,
        stable_ms=stable_ms,
    )
    previous_chord_name: str | None = None
    camera_kwargs = {"mirror_input": True} if mirror_input else {}
    with open_two_hand_camera(camera_index, model, **camera_kwargs) as frames:
        for frame in frames:
            mode = "Learned classifier" if classifier else "Geometry baseline"
            result = recognizer.process_frame(
                frame.left_points, frame.right_points, frame.timestamp
            )
            chord_text = (
                f"{result.chord.name}  {' '.join(result.chord.notes)}" if result.chord else "None"
            )
            chord_name = result.chord.name if result.chord else None
            if chord_name != previous_chord_name:
                print(
                    f"Left: {result.left_pose or 'None'} | "
                    f"Right: {result.right_pose or 'None'} | Chord: {chord_text}",
                    flush=True,
                )
                previous_chord_name = chord_name
            left_status = result.left_pose or ("detected" if frame.left_points else "missing")
            right_status = result.right_pose or ("detected" if frame.right_points else "missing")
            lines = (
                f"Two-hand | {mode}",
                f"Left: {left_status} | Right: {right_status}",
                f"Chord: {chord_text}",
                "Q / Esc: quit",
            )
            key = show_frame(WINDOW, frame.image, lines)
            if key is not None and ord("A") <= key <= ord("Z"):
                key += 32
            if key in (None, ord("q"), 27):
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
    parser.add_argument(
        "--mirror-input",
        action="store_true",
        help="Use if your webcam already mirrors the raw video feed",
    )
    parser.add_argument(
        "--two-hand",
        action="store_true",
        help="Enable simultaneous two-hand chord playback",
    )
    args = parser.parse_args()
    if not 0 < args.pinch_threshold <= 1:
        parser.error("--pinch-threshold must be greater than 0 and at most 1")
    if not 0 < args.min_confidence <= 1:
        parser.error("--min-confidence must be greater than 0 and at most 1")
    if args.stable_ms < 0:
        parser.error("--stable-ms must be nonnegative")
    if not args.model.is_file() and not args.model.is_absolute():
        candidate = WORKSPACE_ROOT / args.model
        if candidate.is_file():
            args.model = candidate
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}. See README.md for setup instructions.")
    try:
        classifier = ChordClassifier.load(args.classifier) if args.classifier else None
        if args.two_hand:
            two_hand_mapping = load_two_hand_mapping(args.mapping) if args.mapping else None
            run_two_hand(
                args.camera,
                args.model,
                args.pinch_threshold,
                args.stable_ms,
                classifier,
                args.min_confidence,
                two_hand_mapping,
                mirror_input=args.mirror_input,
            )
        else:
            mapping = (
                load_mapping(
                    args.mapping, classifier.labels if classifier else tuple(DEFAULT_MAPPING)
                )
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
                mirror_input=args.mirror_input,
            )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
