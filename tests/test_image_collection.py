import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from music_hands import camera
from music_hands.camera import HandFrame
from music_hands.cli import main
from music_hands.core.image_samples import (
    ImageSample,
    list_saved_takes,
    save_image_take,
    saved_takes,
)
from music_hands.dataset import load_samples
from music_hands.tasks.data import collect, inspect
from music_hands.tasks.data.guide import POSES, draw_guide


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


def test_collector_explains_why_a_hand_cannot_be_sampled() -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    points = tuple((i / 20, (i % 5) / 8, 0.0) for i in range(21))
    image_points = tuple((0.25 + i / 40, 0.3 + (i % 5) / 10) for i in range(21))
    left = HandFrame(image, points, 0, image_points, "left")
    assert collect.hand_problem(left, "left") is None
    assert "only one hand" in collect.hand_problem(HandFrame(image, (), 0, hand_count=2), "left")
    assert "No hand" in collect.hand_problem(HandFrame(image, (), 0, hand_count=0), "left")
    assert "Detected your right hand" in collect.hand_problem(replace(left, hand="right"), "left")
    outside = replace(left, image_points=((1.2, 0.5),) + image_points[1:])
    assert "inside the frame" in collect.hand_problem(outside, "left")
    assert collect.crop_hand(outside, "left") is None


def test_space_without_a_valid_hand_shows_a_notice_and_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.task"
    model.touch()
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    frames = [HandFrame(image, (), timestamp, hand_count=0) for timestamp in range(0, 400, 100)]
    statuses = []

    @contextmanager
    def fake_camera(*_, **__):
        yield iter(frames)

    keys = iter((ord(" "), -1, -1, ord("q")))
    original_hud = collect.draw_hud

    def record_hud(preview, title, detail, status, *rest):
        statuses.append(status)
        return original_hud(preview, title, detail, status, *rest)

    monkeypatch.setattr(collect, "open_hand_camera", fake_camera)
    monkeypatch.setattr(collect, "show_frame", lambda *_: next(keys))
    monkeypatch.setattr(collect, "draw_hud", record_hud)
    dataset = tmp_path / "dataset"
    main(["data", "collect", "--model", str(model), "--dataset", str(dataset), "--hand", "left"])
    assert statuses[0].startswith("No hand detected")
    assert statuses[1].startswith("Can't start: No hand detected")
    assert dataset.is_dir() and not any(dataset.iterdir())


@pytest.mark.parametrize("hand", ["left", "right"])
def test_every_pose_guide_draws_a_mirrored_silhouette(hand: str) -> None:
    image = np.zeros((360, 480, 3), dtype=np.uint8)
    for take_index, label in enumerate(POSES):
        guide = draw_guide(image, hand, label, take_index)
        assert guide.shape == image.shape
        assert guide.any()
        assert not image.any()
    left = draw_guide(image, "left", "count_5", 0).any(axis=2)
    right = draw_guide(image, "right", "count_5", 0).any(axis=2)
    assert (left & right[:, ::-1]).sum() / left.sum() > 0.95
    thumb_side = left[:, : image.shape[1] // 2].sum() - left[:, image.shape[1] // 2 :].sum()
    assert thumb_side < 0  # A left palm shows its thumb on the right in a mirrored preview.


def test_camera_detects_handedness_before_mirroring_the_preview() -> None:
    raw = np.zeros((4, 8, 3), dtype=np.uint8)
    raw[:, :2] = 255
    seen = []

    class FakeCamera:
        def read(self):
            return True, raw

    class FakeLandmarker:
        def detect_for_video(self, image, timestamp):
            seen.append(image.numpy_view().copy())
            point = SimpleNamespace(x=0.1, y=0.2, z=0.0)
            return SimpleNamespace(
                hand_landmarks=[[point] * 21],
                hand_world_landmarks=[[point] * 21],
                handedness=[[SimpleNamespace(category_name="Left")]],
            )

    frame = next(camera._frames(FakeCamera(), FakeLandmarker(), annotate=False))
    assert seen[0][:, :2].all() and not seen[0][:, 2:].any()
    assert frame.image[:, -2:].all() and not frame.image[:, :-2].any()
    assert frame.hand == "left"
    assert frame.image_points[0] == pytest.approx((0.9, 0.2))


def test_hand_problem_allows_minor_edge_jitter_and_rejects_out_of_frame() -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    points = tuple((i / 20, (i % 5) / 8, 0.0) for i in range(21))
    image_points = tuple((0.25 + i / 40, 0.3 + (i % 5) / 10) for i in range(21))
    slightly_low = replace(
        HandFrame(image, points, 0, image_points, "left"),
        image_points=((0.5, 1.02),) + image_points[1:],
    )
    assert collect.hand_problem(slightly_low, "left") is None
    assert collect.crop_hand(slightly_low, "left") is not None


def test_mirror_input_and_gallery_render_recorded_images(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    crop = np.full((60, 60, 3), (40, 120, 200), dtype=np.uint8)
    ok, png = cv2.imencode(".png", crop)
    assert ok
    samples = [ImageSample(png.tobytes(), ((0.1, 0.2, 0.0),) * 21, 100 * i) for i in range(3)]
    save_image_take(tmp_path, "sess", "left", "count_1", samples)
    takes = list_saved_takes(tmp_path)
    assert len(takes) == 1

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    sheet = collect.review_preview(frame, [crop, crop, crop])
    assert sheet.shape == frame.shape
    assert sheet.any()

    sidebar = collect.draw_sidebar(240, "left", "count_1", "C", [crop], [("T1", crop)], 1, False)
    assert sidebar.shape[0] == 240
    assert sidebar.any()

    gallery = inspect.render_take_gallery(takes[0], 0, 1)
    assert gallery.shape == (inspect.GALLERY_H, inspect.GALLERY_W, 3)

    main(["data", "inspect", "--dataset", str(tmp_path), "--summary"])
    out = capsys.readouterr().out
    assert "count_1" in out
    assert "Total: 1 takes, 3 images" in out
