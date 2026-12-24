import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from music_hands.camera import HandFrame
from music_hands.cli import main
from music_hands.core.image_samples import ImageSample, save_image_take, saved_takes
from music_hands.dataset import load_samples
from music_hands.tasks.data import collect
from music_hands.tasks.data.guide import POSES


def test_guided_capture_saves_reviewed_unannotated_images_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.task"
    model.touch()
    dataset = tmp_path / "dataset"
    image = np.full((240, 320, 3), (24, 58, 130), dtype=np.uint8)
    frame = HandFrame(
        image,
        tuple((i / 20, (i % 5) / 8, 0.0) for i in range(21)),
        0,
        tuple((0.25 + i / 40, 0.3 + (i % 5) / 10) for i in range(21)),
        "left",
    )
    camera_calls = []

    @contextmanager
    def fake_camera(camera, model_path, **options):
        camera_calls.append((camera, model_path, options))
        yield iter(
            (
                frame,
                replace(frame, timestamp=1000, hand="right"),
                replace(frame, timestamp=1100),
                replace(frame, timestamp=1199),
                replace(frame, timestamp=1200),
            )
        )

    keys = iter((ord(" "), -1, -1, -1, 13))
    monkeypatch.setattr(collect, "open_hand_camera", fake_camera)
    monkeypatch.setattr(collect, "show_frame", lambda *_: next(keys))
    args = [
        "data",
        "collect",
        "--model",
        str(model),
        "--dataset",
        str(dataset),
        "--hand",
        "left",
        "--pose",
        "count_2",
        "--takes",
        "1",
        "--samples",
        "2",
    ]
    main(args)
    [manifest] = dataset.glob("take-*/samples.jsonl")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert [(row["hand"], row["label"], row["timestamp_ms"]) for row in rows] == [
        ("left", "count_2", 1100),
        ("left", "count_2", 1200),
    ]
    for row in rows:
        crop = cv2.imread(str(manifest.parent / row["image"]))
        assert crop.shape[0] < image.shape[0]
        assert crop.shape[1] < image.shape[1]
        assert np.all(crop == (24, 58, 130))
    assert len(load_samples(dataset, tuple(POSES))) == 2
    assert saved_takes(dataset) == {("left", "count_2"): 1}
    main(args)
    assert camera_calls == [(0, model, {"annotate": False, "reject_multiple": True})]


def test_failed_take_does_not_publish_a_partial_dataset(tmp_path: Path) -> None:
    valid = ImageSample(b"png", ((0.0, 0.0, 0.0),) * 21, 0)
    invalid = replace(valid, landmarks=((float("nan"), 0.0, 0.0),) * 21)
    with pytest.raises(ValueError):
        save_image_take(tmp_path, "session", "left", "count_2", (valid, invalid))
    assert list(tmp_path.iterdir()) == []
