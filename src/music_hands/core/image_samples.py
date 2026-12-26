"""Store complete, labeled image takes and their training landmarks."""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from music_hands.core.workspace import workspace_output
from music_hands.gestures import Point


@dataclass(frozen=True)
class ImageSample:
    png: bytes
    landmarks: tuple[Point, ...]
    timestamp_ms: int


@dataclass(frozen=True)
class SavedTake:
    path: Path
    take: str
    hand: str
    label: str
    images: tuple[Path, ...]


def read_image(path: Path) -> np.ndarray | None:
    """Load a BGR image reliably across Unicode paths, returning None if unreadable."""
    try:
        if not path.is_file():
            return None
        buffer = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        if buffer.size == 0:
            return None
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except OSError:
        return None


def list_saved_takes(dataset: Path) -> list[SavedTake]:
    """Return saved image takes from a dataset directory."""
    if not dataset.is_dir():
        return []
    takes: list[SavedTake] = []
    for manifest in sorted(dataset.glob("take-*/samples.jsonl")):
        take_dir = manifest.parent.resolve()
        rows: list[dict] = []
        for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected JSON object")
                hand = row["hand"]
                label = row["label"]
                take_name = row.get("take", manifest.parent.name)
                if (
                    hand not in {"left", "right"}
                    or not isinstance(label, str)
                    or not label.strip()
                    or not isinstance(take_name, str)
                    or not take_name.strip()
                ):
                    raise ValueError("Invalid take metadata")
                if "image" in row:
                    image_name = row["image"]
                    if not isinstance(image_name, str) or not image_name.strip():
                        raise ValueError("Invalid image filename")
                    resolved_img = (take_dir / image_name).resolve()
                    if not resolved_img.is_relative_to(take_dir):
                        raise ValueError("Image path escapes take directory")
                rows.append(row)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid take manifest at {manifest}:{line_number}") from error
        if not rows:
            continue
        first = rows[0]
        hand, label = first["hand"], first["label"]
        if any(row["hand"] != hand or row["label"] != label for row in rows):
            raise ValueError(f"Inconsistent hand or pose label in {manifest}")
        images = tuple(manifest.parent / row["image"] for row in rows if "image" in row)
        takes.append(
            SavedTake(
                path=manifest.parent,
                take=first.get("take", manifest.parent.name),
                hand=hand,
                label=label,
                images=images,
            )
        )
    return takes


def saved_takes(dataset: Path) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for take in list_saved_takes(dataset):
        counts[take.hand, take.label] += 1
    return counts


def save_image_take(
    dataset: Path, session: str, hand: str, label: str, samples: Sequence[ImageSample]
) -> Path:
    """Publish a take only after all images and metadata have been written."""
    if not samples or hand not in {"left", "right"} or not label or not session:
        raise ValueError("A take needs a session, hand, pose label and samples")
    dataset = workspace_output(dataset)
    if dataset.exists() and not dataset.is_dir():
        raise ValueError(f"Dataset path must be a directory, not a file: {dataset}")
    dataset.mkdir(parents=True, exist_ok=True)
    take = f"take-{uuid4().hex}"
    destination = dataset / take
    with TemporaryDirectory(prefix=".capture-", dir=dataset) as temporary:
        staging = Path(temporary) / take
        staging.mkdir()
        with (staging / "samples.jsonl").open("w", encoding="utf-8") as manifest:
            for index, sample in enumerate(samples, start=1):
                filename = f"{index:04d}.png"
                (staging / filename).write_bytes(sample.png)
                row = {
                    "schema_version": 1,
                    "mapping_version": "two-hand-v1",
                    "session_id": session,
                    "take": take,
                    "frame_index": index,
                    "timestamp_ms": sample.timestamp_ms,
                    "hand": hand,
                    "label": label,
                    "landmarks": sample.landmarks,
                    "image": filename,
                }
                manifest.write(json.dumps(row, allow_nan=False) + "\n")
        staging.replace(destination)
    return destination
