"""Store complete, labeled image takes and their training landmarks."""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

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


def list_saved_takes(dataset: Path) -> list[SavedTake]:
    """Return saved image takes from a dataset directory."""
    if not dataset.is_dir():
        return []
    takes: list[SavedTake] = []
    for manifest in sorted(dataset.glob("take-*/samples.jsonl")):
        rows = [
            json.loads(line)
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            continue
        first = rows[0]
        images = tuple(manifest.parent / row["image"] for row in rows if "image" in row)
        takes.append(
            SavedTake(
                path=manifest.parent,
                take=first.get("take", manifest.parent.name),
                hand=first["hand"],
                label=first["label"],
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
        staging.rename(destination)
    return destination
