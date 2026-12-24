"""Capture guided, labeled images and landmarks from the webcam."""

import argparse
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from music_hands.camera import HandFrame, draw_landmarks, open_hand_camera, show_frame
from music_hands.classifier import extract_features
from music_hands.core.image_samples import ImageSample, save_image_take, saved_takes
from music_hands.core.workspace import ARTIFACTS, workspace_output
from music_hands.tasks.data.guide import POSES, draw_guide

WINDOW = "Music Hands - Guided Image Collection"
READY, WAITING, RECORDING, PROBLEM = (96, 200, 80), (60, 170, 240), (60, 60, 230), (70, 90, 235)
NOTICE_MS = 1800


def hand_problem(frame: HandFrame, hand: str) -> str | None:
    """Explain why a frame cannot be sampled for the requested hand."""
    if frame.hand_count > 1:
        return "Keep only one hand in view"
    if not frame.points or len(frame.image_points) != 21:
        return f"No hand detected. Show your {hand} hand"
    if frame.hand != hand:
        return f"Detected your {frame.hand or 'other'} hand. Show your {hand} hand"
    if extract_features(frame.points) is None:
        return "Hand landmarks are unclear. Hold still"
    if not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in frame.image_points):
        return "Move your whole hand inside the frame"
    height, width = frame.image.shape[:2]
    xs, ys = zip(*frame.image_points, strict=True)
    if max((max(xs) - min(xs)) * width, (max(ys) - min(ys)) * height) < 24:
        return "Move your hand closer to the camera"
    return None


def crop_hand(frame: HandFrame, hand: str) -> np.ndarray | None:
    if hand_problem(frame, hand) is not None:
        return None
    height, width = frame.image.shape[:2]
    xs, ys = zip(*frame.image_points, strict=True)
    left, right = min(xs) * width, max(xs) * width
    top, bottom = min(ys) * height, max(ys) * height
    padding = 0.25 * max(right - left, bottom - top)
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
    top, bottom = min(80, height // 4), min(64, height // 4)
    factor = min(width / crop.shape[1], (height - top - bottom) / crop.shape[0])
    resized = cv2.resize(
        crop, (max(1, int(crop.shape[1] * factor)), max(1, int(crop.shape[0] * factor)))
    )
    preview = np.zeros_like(frame)
    x = (width - resized.shape[1]) // 2
    y = top + (height - top - bottom - resized.shape[0]) // 2
    preview[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return preview


def _text(image: np.ndarray, text: str, origin: tuple[int, int], size: float, weight: int) -> None:
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, size, (245, 245, 245), weight, cv2.LINE_AA
    )


def draw_hud(
    image: np.ndarray,
    title: str,
    detail: str,
    status: str,
    tone: tuple[int, int, int],
    controls: str,
    progress: float | None = None,
) -> np.ndarray:
    """Draw translucent header and footer bars with a coloured status badge."""
    height, width = image.shape[:2]
    top, bottom = min(80, height // 4), min(64, height // 4)
    shade = image.copy()
    cv2.rectangle(shade, (0, 0), (width, top), (24, 20, 18), -1)
    cv2.rectangle(shade, (0, height - bottom), (width, height), (24, 20, 18), -1)
    hud = cv2.addWeighted(shade, 0.72, image, 0.28, 0)
    hud[top : height - bottom] = image[top : height - bottom]
    _text(hud, title, (16, 32), 0.75, 2)
    _text(hud, detail, (16, 62), 0.55, 1)

    font, size = cv2.FONT_HERSHEY_SIMPLEX, 0.6
    (text_width, text_height), _ = cv2.getTextSize(status, font, size, 2)
    badge_top = height - bottom + 14
    badge = (16, badge_top, 16 + text_width + 28, badge_top + text_height + 18)
    cv2.rectangle(hud, badge[:2], badge[2:], tone, -1, cv2.LINE_AA)
    _text(hud, status, (30, badge_top + text_height + 9), size, 2)
    (controls_width, _), _ = cv2.getTextSize(controls, font, 0.5, 1)
    if badge[2] + 24 + controls_width < width:
        _text(hud, controls, (width - controls_width - 16, badge_top + text_height + 7), 0.5, 1)
    if progress is not None:
        filled = int(width * min(max(progress, 0.0), 1.0))
        cv2.rectangle(hud, (0, height - bottom - 6), (width, height - bottom), (60, 60, 60), -1)
        cv2.rectangle(hud, (0, height - bottom - 6), (filled, height - bottom), tone, -1)
    return hud


def run(args: argparse.Namespace) -> None:
    if args.takes < 1 or args.samples < 1:
        raise ValueError("--takes and --samples must be positive")
    args.dataset = workspace_output(args.dataset)
    targets = iter(_targets(args))
    target = next(targets, None)
    if target is None:
        print(f"All requested takes already saved in {args.dataset}")
        return
    if not args.model.is_file():
        raise ValueError(f"Hand landmarker model not found: {args.model}")
    args.dataset.mkdir(parents=True, exist_ok=True)
    print(f"Saving accepted takes to {args.dataset}", flush=True)

    session = uuid4().hex
    samples: list[ImageSample] = []
    next_sample: int | None = None
    last_crop = None
    notice: tuple[str, int] | None = None
    with open_hand_camera(args.camera, args.model, annotate=False, reject_multiple=True) as frames:
        for frame in frames:
            hand, pose, take_index = target
            problem = hand_problem(frame, hand)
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
            preview = draw_guide(frame.image, hand, pose, take_index)
            if frame.image_points:
                draw_landmarks(preview, frame.image_points, READY if problem is None else PROBLEM)
            status, tone = ("Ready - press Space", READY) if problem is None else (problem, PROBLEM)
            controls = "Space: capture   N: skip   Q: quit"
            progress = None
            if review and last_crop is not None:
                status, tone = "Review this crop", READY
                controls = "Enter: save take   R: retry   Q: quit"
                preview = review_preview(frame.image, last_crop)
            elif next_sample is not None:
                remaining = next_sample - frame.timestamp
                if not samples and remaining > 100:
                    status, tone = f"Hold the pose... {remaining / 1000:.1f}s", WAITING
                elif problem is None:
                    status, tone = f"Recording {len(samples)}/{args.samples}", RECORDING
                else:
                    status = f"Paused: {problem}"
                progress = len(samples) / args.samples
                controls = "R: cancel   Q: quit"
            elif notice is not None and frame.timestamp < notice[1]:
                status, tone = notice[0], PROBLEM

            meaning = left if hand == "left" else right
            preview = draw_hud(
                preview,
                f"{hand.title()} hand  |  {pose}  |  Take {take_index + 1}/{args.takes}",
                f"{description}  ->  {meaning}",
                status,
                tone,
                controls,
                progress,
            )
            key = show_frame(WINDOW, preview, ())
            if key in (None, ord("q"), 27):
                if samples:
                    print("Quit before saving; the unfinished take was discarded.")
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
            elif next_sample is None and key == ord(" "):
                if crop is not None:
                    next_sample = frame.timestamp + 1000
                    notice = None
                else:
                    notice = (f"Can't start: {problem}", frame.timestamp + NOTICE_MS)
