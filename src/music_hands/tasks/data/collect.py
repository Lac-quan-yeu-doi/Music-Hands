"""Capture guided, labeled images and landmarks from the webcam."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from music_hands.camera import (
    HandFrame,
    draw_landmarks,
    normalize_key,
    open_hand_camera,
    show_frame,
)
from music_hands.classifier import extract_features
from music_hands.core.image_samples import (
    ImageSample,
    SavedTake,
    list_saved_takes,
    read_image,
    save_image_take,
    saved_takes,
)
from music_hands.core.workspace import ARTIFACTS, WORKSPACE_ROOT, workspace_output
from music_hands.tasks.data.guide import POSES, draw_guide

WINDOW = "Music Hands - Guided Image Collection"
READY, WAITING, RECORDING, PROBLEM = (88, 198, 112), (65, 175, 240), (65, 80, 235), (75, 95, 235)
PANEL_BG, CARD_BG, BORDER_COLOR = (26, 26, 30), (38, 39, 45), (68, 70, 80)
MUTED_TEXT, LIGHT_TEXT = (165, 168, 178), (242, 244, 248)
NOTICE_MS = 1800
EDGE_MARGIN = 0.05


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
    if not all(
        -EDGE_MARGIN <= x <= 1 + EDGE_MARGIN and -EDGE_MARGIN <= y <= 1 + EDGE_MARGIN
        for x, y in frame.image_points
    ):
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
    crop = frame.image[
        max(0, int(top - padding)) : min(height, int(bottom + padding + 1)),
        max(0, int(left - padding)) : min(width, int(right + padding + 1)),
    ]
    return crop if crop.size > 0 else None


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=ARTIFACTS / "datasets/chord-poses")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--hand", choices=("both", "left", "right"), default="both")
    parser.add_argument("--pose", choices=tuple(POSES), help="Collect just one pose")
    parser.add_argument(
        "--takes", type=int, default=2, help="Takes per hand and pose (default: %(default)s)"
    )
    parser.add_argument(
        "--samples", type=int, default=10, help="Images per take (default: %(default)s)"
    )
    parser.add_argument(
        "--mirror-input",
        action="store_true",
        help="Use if your webcam already mirrors the raw video feed",
    )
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


def _fit_thumbnail(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if width < 1 or height < 1:
        return np.zeros((max(0, height), max(0, width), 3), dtype=np.uint8)
    canvas = np.full((height, width, 3), CARD_BG, dtype=np.uint8)
    if image.size == 0 or image.shape[0] < 1 or image.shape[1] < 1:
        return canvas
    pad = 4 if width > 6 and height > 6 else 0
    factor = min((width - pad) / image.shape[1], (height - pad) / image.shape[0])
    tw = min(width, max(1, int(image.shape[1] * factor)))
    th = min(height, max(1, int(image.shape[0] * factor)))
    resized = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    x = (width - tw) // 2
    y = (height - th) // 2
    canvas[y : y + th, x : x + tw] = resized
    return canvas


def review_preview(frame: np.ndarray, crops: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    """Render a contact sheet of recorded crops from the completed take."""
    items = [crops] if isinstance(crops, np.ndarray) else list(crops)
    height, width = frame.shape[:2]
    top, bottom = min(76, height // 4), min(60, height // 4)
    preview = np.full_like(frame, PANEL_BG)
    if not items or height < 4 or width < 4:
        return preview

    sample_indices = np.linspace(0, len(items) - 1, min(6, len(items)), dtype=int)
    selected = [(int(idx) + 1, items[int(idx)]) for idx in sample_indices]
    cols = 1 if len(selected) == 1 else (2 if len(selected) <= 4 else 3)
    rows = (len(selected) + cols - 1) // cols
    avail_h = max(1, height - top - bottom)
    pad_y = 24 if avail_h > 64 else 2
    pad_x = 32 if width > 96 else 2
    area_h = max(1, avail_h - pad_y)
    area_w = max(1, width - pad_x)
    gap = 10 if min(area_w, area_h) >= 80 else (2 if min(area_w, area_h) >= 16 else 0)
    cell_w = max(1, (area_w - gap * (cols - 1)) // cols)
    cell_h = max(1, (area_h - gap * (rows - 1)) // rows)
    grid_w = cell_w * cols + gap * (cols - 1)
    grid_h = cell_h * rows + gap * (rows - 1)
    start_x = max(0, (width - grid_w) // 2)
    start_y = max(0, top + (avail_h - grid_h) // 2)

    for slot, (frame_num, crop) in enumerate(selected):
        r, c = divmod(slot, cols)
        x = start_x + c * (cell_w + gap)
        y = start_y + r * (cell_h + gap)
        actual_w = min(cell_w, width - x)
        actual_h = min(cell_h, height - y)
        if actual_w < 1 or actual_h < 1:
            continue
        thumb = _fit_thumbnail(crop, actual_w, actual_h)
        preview[y : y + actual_h, x : x + actual_w] = thumb
        cv2.rectangle(preview, (x, y), (x + actual_w - 1, y + actual_h - 1), BORDER_COLOR, 1)
        if actual_w >= 28 and actual_h >= 20:
            _text(preview, f"#{frame_num}", (x + 6, y + 18), 0.45, 1, LIGHT_TEXT)
    return preview


def _text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    size: float,
    weight: int,
    color: tuple[int, int, int] = LIGHT_TEXT,
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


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
    top, bottom = min(76, height // 4), min(60, height // 4)
    shade = image.copy()
    cv2.rectangle(shade, (0, 0), (width, top), (22, 22, 26), -1)
    cv2.rectangle(shade, (0, height - bottom), (width, height), (22, 22, 26), -1)
    hud = cv2.addWeighted(shade, 0.84, image, 0.16, 0)
    hud[top : height - bottom] = image[top : height - bottom]
    _text(hud, title, (16, 30), 0.68, 2)
    _text(hud, detail, (16, 56), 0.48, 1, MUTED_TEXT)

    font, size = cv2.FONT_HERSHEY_SIMPLEX, 0.52
    (text_width, text_height), _ = cv2.getTextSize(status, font, size, 1)
    badge_top = height - bottom + 14
    badge = (16, badge_top, 16 + text_width + 24, badge_top + text_height + 16)
    cv2.rectangle(hud, badge[:2], badge[2:], tone, -1, cv2.LINE_AA)
    _text(hud, status, (28, badge_top + text_height + 7), size, 1, (255, 255, 255))
    (controls_width, _), _ = cv2.getTextSize(controls, font, 0.45, 1)
    if badge[2] + 20 + controls_width < width:
        _text(
            hud,
            controls,
            (width - controls_width - 16, badge_top + text_height + 6),
            0.45,
            1,
            MUTED_TEXT,
        )
    if progress is not None:
        filled = int(width * min(max(progress, 0.0), 1.0))
        cv2.rectangle(hud, (0, height - bottom - 5), (width, height - bottom), (52, 54, 62), -1)
        cv2.rectangle(hud, (0, height - bottom - 5), (filled, height - bottom), tone, -1)
    return hud


def _load_saved_thumbnails(
    takes: Sequence[SavedTake], hand: str, pose: str, limit: int = 4
) -> list[tuple[str, np.ndarray]]:
    thumbs: list[tuple[str, np.ndarray]] = []
    matching = [take for take in takes if take.hand == hand and take.label == pose]
    for idx, take in enumerate(reversed(matching[-limit:]), start=1):
        if not take.images:
            continue
        mid = take.images[len(take.images) // 2]
        img = read_image(mid)
        if img is not None:
            thumbs.append((f"T{len(matching) - idx + 1}", img))
    return thumbs


def draw_sidebar(
    height: int,
    hand: str,
    pose: str,
    meaning: str,
    captured_crops: Sequence[np.ndarray],
    saved_thumbs: Sequence[tuple[str, np.ndarray]],
    saved_count: int,
    mirrored: bool,
    overall_done: int | None = None,
    overall_total: int | None = None,
) -> np.ndarray:
    """Render a side panel showing target details and recorded image thumbnails."""
    panel_w = 248
    panel = np.full((height, panel_w, 3), PANEL_BG, dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, height), BORDER_COLOR, 1)

    _text(panel, "TARGET", (16, 26), 0.44, 1, MUTED_TEXT)
    _text(panel, f"{hand.upper()}  |  {pose}", (16, 48), 0.56, 2, LIGHT_TEXT)
    _text(panel, f"Meaning: {meaning}", (16, 68), 0.44, 1, (140, 215, 195))
    mirror_label = "Mirror: ON (M)" if mirrored else "Mirror: OFF (M)"
    _text(panel, mirror_label, (16, 88), 0.40, 1, MUTED_TEXT)
    y_cursor = 110
    if overall_done is not None and overall_total:
        _text(
            panel,
            f"Overall: {overall_done}/{overall_total} takes",
            (16, 108),
            0.40,
            1,
            MUTED_TEXT,
        )
        bar_w = panel_w - 32
        filled = int(bar_w * min(max(overall_done / overall_total, 0.0), 1.0))
        cv2.rectangle(panel, (16, 114), (16 + bar_w, 120), CARD_BG, -1)
        if filled > 0:
            cv2.rectangle(panel, (16, 114), (16 + filled, 120), READY, -1)
        y_cursor = 138
    _text(
        panel,
        f"CAPTURED NOW ({len(captured_crops)})",
        (16, y_cursor),
        0.43,
        1,
        MUTED_TEXT,
    )
    y_cursor += 10
    thumb_w, thumb_h, gap = 66, 52, 8
    recent = list(enumerate(captured_crops, start=1))[-6:]
    for slot in range(6):
        r, c = divmod(slot, 3)
        x = 16 + c * (thumb_w + gap)
        y = y_cursor + r * (thumb_h + gap)
        if y + thumb_h > height - 16:
            break
        if slot < len(recent):
            frame_idx, crop = recent[slot]
            panel[y : y + thumb_h, x : x + thumb_w] = _fit_thumbnail(crop, thumb_w, thumb_h)
            cv2.rectangle(panel, (x, y), (x + thumb_w - 1, y + thumb_h - 1), READY, 1)
            _text(panel, f"#{frame_idx}", (x + 4, y + 14), 0.36, 1, LIGHT_TEXT)
        else:
            cv2.rectangle(panel, (x, y), (x + thumb_w - 1, y + thumb_h - 1), CARD_BG, -1)
            cv2.rectangle(panel, (x, y), (x + thumb_w - 1, y + thumb_h - 1), BORDER_COLOR, 1)

    y_saved = y_cursor + 2 * (thumb_h + gap) + 22
    if y_saved + 70 < height:
        _text(
            panel,
            f"SAVED TAKES ({saved_count})",
            (16, y_saved),
            0.43,
            1,
            MUTED_TEXT,
        )
        y_saved += 10
        sw, sh = 104, 62
        for slot in range(4):
            r, c = divmod(slot, 2)
            x = 16 + c * (sw + 8)
            y = y_saved + r * (sh + 8)
            if y + sh > height - 12:
                break
            if slot < len(saved_thumbs):
                label, img = saved_thumbs[slot]
                panel[y : y + sh, x : x + sw] = _fit_thumbnail(img, sw, sh)
                cv2.rectangle(panel, (x, y), (x + sw - 1, y + sh - 1), BORDER_COLOR, 1)
                _text(panel, label, (x + 5, y + 15), 0.38, 1, LIGHT_TEXT)
            else:
                cv2.rectangle(panel, (x, y), (x + sw - 1, y + sh - 1), CARD_BG, -1)
                cv2.rectangle(panel, (x, y), (x + sw - 1, y + sh - 1), BORDER_COLOR, 1)
    return panel


def _flip_frame(frame: HandFrame) -> HandFrame:
    swapped = {"left": "right", "right": "left"}.get(frame.hand or "", frame.hand)
    flipped_pts = tuple((1 - x, y) for x, y in frame.image_points)
    flipped_world = tuple((-x, y, z) for x, y, z in frame.points)
    return replace(
        frame,
        image=cv2.flip(frame.image, 1),
        points=flipped_world,
        image_points=flipped_pts,
        hand=swapped,
    )


def run(args: argparse.Namespace) -> None:
    if args.takes < 1 or args.samples < 1:
        raise ValueError("--takes and --samples must be positive")
    args.dataset = workspace_output(args.dataset)
    if args.dataset.exists() and not args.dataset.is_dir():
        raise ValueError(f"Dataset path must be a directory, not a file: {args.dataset}")
    hands = ("left", "right") if args.hand == "both" else (args.hand,)
    poses = (args.pose,) if args.pose else tuple(POSES)
    overall_total = len(hands) * len(poses) * args.takes
    targets = iter(_targets(args))
    target = next(targets, None)
    if target is None:
        print(f"All requested takes already saved in {args.dataset}")
        return
    if not args.model.is_file() and not args.model.is_absolute():
        candidate = WORKSPACE_ROOT / args.model
        if candidate.is_file():
            args.model = candidate
    if not args.model.is_file():
        raise ValueError(f"Hand landmarker model not found: {args.model}")
    args.dataset.mkdir(parents=True, exist_ok=True)
    print(f"Saving accepted takes to {args.dataset}", flush=True)

    session = uuid4().hex
    samples: list[ImageSample] = []
    captured_crops: list[np.ndarray] = []
    next_sample: int | None = None
    notice: tuple[str, tuple[int, int, int], int] | None = None
    flip_live = False
    mirror_cli = bool(getattr(args, "mirror_input", False))
    all_saved = list_saved_takes(args.dataset)
    cached_key: tuple[str, str] | None = None
    saved_thumbs: list[tuple[str, np.ndarray]] = []
    saved_count = 0
    overall_done = 0

    camera_kwargs: dict[str, bool] = {"annotate": False, "reject_multiple": True}
    if mirror_cli:
        camera_kwargs["mirror_input"] = True

    with open_hand_camera(args.camera, args.model, **camera_kwargs) as frames:
        for raw_frame in frames:
            frame = _flip_frame(raw_frame) if flip_live else raw_frame
            hand, pose, take_index = target
            if cached_key != (hand, pose):
                saved_thumbs = _load_saved_thumbnails(all_saved, hand, pose)
                saved_count = sum(1 for t in all_saved if t.hand == hand and t.label == pose)
                per_target: dict[tuple[str, str], int] = {}
                for t in all_saved:
                    if t.hand in hands and t.label in poses:
                        key_pair = (t.hand, t.label)
                        per_target[key_pair] = min(args.takes, per_target.get(key_pair, 0) + 1)
                overall_done = sum(per_target.values())
                cached_key = (hand, pose)

            problem = hand_problem(frame, hand)
            crop = crop_hand(frame, hand)
            review = len(samples) == args.samples
            if not review and next_sample is not None and frame.timestamp >= next_sample:
                if crop is not None:
                    ok, png = cv2.imencode(".png", crop)
                    if not ok:
                        raise OSError("Could not encode the hand image")
                    samples.append(ImageSample(png.tobytes(), frame.points, frame.timestamp))
                    captured_crops.append(crop.copy())
                    next_sample = frame.timestamp + 100
                review = len(samples) == args.samples
                if review:
                    next_sample = None

            description, left, right = POSES[pose]
            preview = draw_guide(frame.image, hand, pose, take_index)
            if frame.image_points:
                draw_landmarks(preview, frame.image_points, READY if problem is None else PROBLEM)
            status, tone = ("Ready - press Space", READY) if problem is None else (problem, PROBLEM)
            controls = "Space: capture   M: flip hand   N: skip   Q: quit"
            progress = None
            if review and captured_crops:
                status, tone = "Take ready - press Enter to save", READY
                controls = "Enter: save take   R: retry   Q: quit"
                preview = review_preview(frame.image, captured_crops)
            elif next_sample is not None:
                remaining = next_sample - frame.timestamp
                if not samples and remaining > 0:
                    if problem is None:
                        status, tone = f"Hold the pose... {remaining / 1000:.1f}s", WAITING
                    else:
                        status, tone = f"Countdown ({remaining / 1000:.1f}s): {problem}", PROBLEM
                elif problem is None:
                    status, tone = f"Recording {len(samples)}/{args.samples}", RECORDING
                else:
                    status, tone = f"Paused: {problem}", PROBLEM
                progress = len(samples) / args.samples
                controls = "R: cancel   Q: quit"
            elif notice is not None and frame.timestamp < notice[2]:
                status, tone = notice[0], notice[1]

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
            sidebar = draw_sidebar(
                preview.shape[0],
                hand,
                pose,
                meaning,
                captured_crops,
                saved_thumbs,
                saved_count,
                flip_live != mirror_cli,
                overall_done,
                overall_total,
            )
            combined = np.hstack((preview, sidebar))
            key = normalize_key(show_frame(WINDOW, combined, ()))
            if key in (None, ord("q"), 27):
                if samples:
                    print("Quit before saving; the unfinished take was discarded.")
                return
            if key == ord("m") and next_sample is None and not review:
                flip_live = not flip_live
            elif key == ord("r") and (next_sample is not None or review):
                samples.clear()
                captured_crops.clear()
                next_sample = None
            elif review and key in (10, 13):
                path = save_image_take(args.dataset, session, hand, pose, samples)
                print(f"Saved {len(samples)} images: {path}", flush=True)
                all_saved = list_saved_takes(args.dataset)
                cached_key = None
                notice = (
                    f"Saved {hand} {pose} ({take_index + 1}/{args.takes})",
                    READY,
                    frame.timestamp + NOTICE_MS,
                )
                target = next(targets, None)
                if target is None:
                    print("Collection session complete.")
                    return
                samples.clear()
                captured_crops.clear()
                next_sample = None
            elif not review and next_sample is None and key == ord("n"):
                nxt = next(targets, None)
                while nxt is not None and (nxt[0], nxt[1]) == (hand, pose):
                    nxt = next(targets, None)
                target = nxt
                if target is None:
                    print("Collection session complete.")
                    return
                notice = (f"Skipped {hand} {pose}", WAITING, frame.timestamp + NOTICE_MS)
                samples.clear()
                captured_crops.clear()
                next_sample = None
            elif not review and next_sample is None and key == ord(" "):
                if crop is not None:
                    next_sample = frame.timestamp + 1000
                    notice = None
                else:
                    notice = (f"Can't start: {problem}", PROBLEM, frame.timestamp + NOTICE_MS)
