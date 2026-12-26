"""Browse and inspect recorded dataset takes and hand images."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from music_hands.camera import normalize_key
from music_hands.core.image_samples import SavedTake, list_saved_takes, read_image
from music_hands.core.workspace import ARTIFACTS, workspace_output
from music_hands.tasks.data.collect import (
    BORDER_COLOR,
    CARD_BG,
    LIGHT_TEXT,
    MUTED_TEXT,
    PANEL_BG,
    PROBLEM,
    _fit_thumbnail,
    _text,
)
from music_hands.tasks.data.guide import POSES

WINDOW = "Music Hands - Recorded Dataset"
GALLERY_W, GALLERY_H = 920, 620


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=ARTIFACTS / "datasets/chord-poses")
    parser.add_argument("--hand", choices=("both", "left", "right"), default="both")
    parser.add_argument("--pose", choices=tuple(POSES), help="Filter to one pose")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print saved take and image counts without opening the viewer",
    )
    parser.set_defaults(run=run)


def filter_takes(
    takes: list[SavedTake], hand: str = "both", pose: str | None = None
) -> list[SavedTake]:
    return [
        take
        for take in takes
        if (hand == "both" or take.hand == hand) and (pose is None or take.label == pose)
    ]


def summarize_takes(takes: list[SavedTake]) -> str:
    if not takes:
        return "No recorded takes found."
    take_counts: Counter[tuple[str, str]] = Counter()
    image_counts: Counter[tuple[str, str]] = Counter()
    for take in takes:
        take_counts[take.hand, take.label] += 1
        image_counts[take.hand, take.label] += len(take.images)
    lines = ["Hand   Pose          Takes  Images"]
    for (hand, label), count in sorted(take_counts.items()):
        lines.append(f"{hand:<6} {label:<13} {count:>5}  {image_counts[hand, label]:>6}")
    lines.append(f"Total: {len(takes)} takes, {sum(image_counts.values())} images")
    return "\n".join(lines)


def render_take_gallery(take: SavedTake, index: int, total: int, page: int = 0) -> np.ndarray:
    """Render a contact sheet of images from a single saved take."""
    canvas = np.full((GALLERY_H, GALLERY_W, 3), PANEL_BG, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (GALLERY_W, 68), (22, 22, 26), -1)
    cv2.rectangle(canvas, (0, GALLERY_H - 48), (GALLERY_W, GALLERY_H), (22, 22, 26), -1)
    title = (
        f"Take {index + 1}/{total}  |  {take.hand.title()} hand  |  "
        f"{take.label}  |  {len(take.images)} images"
    )
    _text(canvas, title, (18, 28), 0.65, 2, LIGHT_TEXT)
    pose_info = POSES.get(take.label)
    if pose_info is not None:
        description, left, right = pose_info
        meaning = left if take.hand == "left" else right
        subtitle = f"Folder: {take.path.name}  |  {description} -> {meaning}"
    else:
        subtitle = f"Folder: {take.path.name}"
    _text(canvas, subtitle, (18, 52), 0.45, 1, MUTED_TEXT)

    per_page = 12
    total_pages = max(1, (len(take.images) + per_page - 1) // per_page)
    page = max(0, min(page, total_pages - 1))
    subset = take.images[page * per_page : (page + 1) * per_page]

    if not subset:
        _text(canvas, "No recorded images in this take.", (18, 120), 0.55, 1, MUTED_TEXT)
    else:
        cols, rows = 4, 3
        margin_x, top_y, gap = 20, 84, 12
        cell_w = (GALLERY_W - margin_x * 2 - gap * (cols - 1)) // cols
        cell_h = (GALLERY_H - top_y - 60 - gap * (rows - 1)) // rows
        for slot, image_path in enumerate(subset):
            r, c = divmod(slot, cols)
            x = margin_x + c * (cell_w + gap)
            y = top_y + r * (cell_h + gap)
            img = read_image(image_path)
            if img is not None:
                canvas[y : y + cell_h, x : x + cell_w] = _fit_thumbnail(img, cell_w, cell_h)
            else:
                cv2.rectangle(canvas, (x, y), (x + cell_w - 1, y + cell_h - 1), CARD_BG, -1)
                _text(canvas, "Missing image", (x + 12, y + cell_h // 2), 0.44, 1, PROBLEM)
            cv2.rectangle(canvas, (x, y), (x + cell_w - 1, y + cell_h - 1), BORDER_COLOR, 1)
            _text(canvas, image_path.stem, (x + 6, y + 18), 0.42, 1, LIGHT_TEXT)

    controls = f"N: next take   P: prev take   J/K: page {page + 1}/{total_pages}   Q/Esc: quit"
    _text(canvas, controls, (18, GALLERY_H - 18), 0.46, 1, MUTED_TEXT)
    return canvas


def run(args: argparse.Namespace) -> None:
    dataset = workspace_output(args.dataset)
    if dataset.exists() and not dataset.is_dir():
        raise ValueError(f"Dataset path must be a directory, not a file: {dataset}")
    takes = filter_takes(list_saved_takes(dataset), args.hand, args.pose)
    print(f"Dataset: {dataset}")
    print(summarize_takes(takes))
    if args.summary or not takes:
        return

    index = 0
    page = 0
    cached_state: tuple[int, int] | None = None
    frame: np.ndarray | None = None
    try:
        while True:
            take = takes[index]
            if cached_state != (index, page) or frame is None:
                frame = render_take_gallery(take, index, len(takes), page)
                cached_state = (index, page)
                cv2.imshow(WINDOW, frame)
            key = normalize_key(cv2.waitKey(30) & 0xFF)
            if key in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            if key == ord("n"):
                index = (index + 1) % len(takes)
                page = 0
            elif key == ord("p"):
                index = (index - 1) % len(takes)
                page = 0
            elif key == ord("j"):
                max_page = max(0, (len(take.images) - 1) // 12)
                page = min(max_page, page + 1)
            elif key == ord("k"):
                page = max(0, page - 1)
    finally:
        cv2.destroyAllWindows()
