"""Capture guided, labeled images and landmarks from the webcam."""

import argparse
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from music_hands.camera import HandFrame, open_hand_camera, show_frame
from music_hands.classifier import extract_features
from music_hands.core.image_samples import ImageSample, save_image_take, saved_takes
from music_hands.core.workspace import ARTIFACTS, workspace_output
from music_hands.tasks.data.guide import POSES, draw_guide

WINDOW = "Music Hands - Guided Image Collection"


def crop_hand(frame: HandFrame, hand: str) -> np.ndarray | None:
    if frame.hand != hand or len(frame.image_points) != 21:
        return None
    if extract_features(frame.points) is None:
        return None
    if not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in frame.image_points):
        return None
    height, width = frame.image.shape[:2]
    xs, ys = zip(*frame.image_points, strict=True)
    left, right = min(xs) * width, max(xs) * width
    top, bottom = min(ys) * height, max(ys) * height
    span = max(right - left, bottom - top)
    if span < 24:
        return None
    padding = 0.25 * span
    return frame.image[
        max(0, int(top - padding)) : min(height, int(bottom + padding + 1)),
        max(0, int(left - padding)) : min(width, int(right + padding + 1)),
    ]


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=ARTIFACTS / "datasets/chord-poses")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--hand", choices=("both", "left", "right"), default="both")
    parser.add_argument("--pose", choices=tuple(POSES), help="Collect just one pose")
    parser.add_argument("--takes", type=int, default=5, help="Takes per hand and pose")
    parser.add_argument("--samples", type=int, default=30, help="Images per take")
    parser.set_defaults(run=run)


def _targets(args: argparse.Namespace) -> list[tuple[str, str, int]]:
    counts = saved_takes(args.dataset)
    hands = ("left", "right") if args.hand == "both" else (args.hand,)
    poses = (args.pose,) if args.pose else tuple(POSES)
    return [
        (hand, pose, index)
        for hand in hands
        for pose in poses
        for index in range(counts[hand, pose], args.takes)
    ]


def review_preview(frame: np.ndarray, crop: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    banner = min(130, height // 2)
    factor = min(width / crop.shape[1], (height - banner) / crop.shape[0])
    resized = cv2.resize(
        crop, (max(1, int(crop.shape[1] * factor)), max(1, int(crop.shape[0] * factor)))
    )
    preview = np.zeros_like(frame)
    x = (width - resized.shape[1]) // 2
    y = banner + (height - banner - resized.shape[0]) // 2
    preview[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return preview


def run(args: argparse.Namespace) -> None:
    if args.takes < 1 or args.samples < 1:
        raise ValueError("--takes and --samples must be positive")
    args.dataset = workspace_output(args.dataset)
    targets = iter(_targets(args))
    target = next(targets, None)
    if target is None:
        print("All requested takes already saved.")
        return
    if not args.model.is_file():
        raise ValueError(f"Hand landmarker model not found: {args.model}")

    session = uuid4().hex
    samples: list[ImageSample] = []
    next_sample: int | None = None
    last_crop = None
    with open_hand_camera(args.camera, args.model, annotate=False, reject_multiple=True) as frames:
        for frame in frames:
            hand, pose, take_index = target
            crop = crop_hand(frame, hand)
            review = len(samples) == args.samples
            if not review and next_sample is not None and frame.timestamp >= next_sample:
                if crop is not None:
                    ok, png = cv2.imencode(".png", crop)
                    if not ok:
                        raise OSError("Could not encode the hand image")
                    samples.append(ImageSample(png.tobytes(), frame.points, frame.timestamp))
                    last_crop = crop.copy()
                    next_sample = frame.timestamp + 100
                review = len(samples) == args.samples

            description, left, right = POSES[pose]
            status = "Ready" if crop is not None else f"Show one fully visible {hand} hand"
            preview = draw_guide(frame.image, hand, pose, take_index)
            controls = "Space: capture   N: skip   Q: quit"
            if review and last_crop is not None:
                status = "Review the last crop"
                controls = "Enter: save take   R: retry   Q: quit"
                preview = review_preview(frame.image, last_crop)
            elif next_sample is not None:
                remaining = next_sample - frame.timestamp
                if not samples and remaining > 100:
                    status = f"Hold the pose. Starting in {remaining / 1000:.1f}s"
                elif crop is not None:
                    status = f"Recording {len(samples)}/{args.samples}"
                controls = "R: cancel   Q: quit"

            key = show_frame(
                WINDOW,
                preview,
                (
                    f"{hand.title()} hand | {pose} | Take {take_index + 1}/{args.takes}",
                    f"{description}   [{left if hand == 'left' else right}]",
                    status,
                    controls,
                ),
            )
            if key in (None, ord("q"), 27):
                return
            if key == ord("r"):
                samples.clear()
                next_sample = last_crop = None
            elif (review and key in (10, 13)) or (next_sample is None and key == ord("n")):
                if review:
                    path = save_image_take(args.dataset, session, hand, pose, samples)
                    print(f"Saved {len(samples)} images: {path}", flush=True)
                target = next(targets, None)
                if target is None:
                    print("Collection session complete.")
                    return
                samples.clear()
                next_sample = last_crop = None
            elif next_sample is None and key == ord(" ") and crop is not None:
                next_sample = frame.timestamp + 1000
