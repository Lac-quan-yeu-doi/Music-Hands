"""Shared camera and landmark detection for prediction and dataset capture."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from music_hands.gestures import Point

CONNECTIONS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16),
    (13, 17, 18, 19, 20),
    (0, 17),
)


@dataclass
class HandFrame:
    image: np.ndarray
    points: tuple[Point, ...]
    timestamp: int


def _frames(
    camera: cv2.VideoCapture, landmarker: mp.tasks.vision.HandLandmarker
) -> Iterator[HandFrame]:
    previous_timestamp = -1
    while True:
        success, frame = camera.read()
        if not success:
            raise RuntimeError("Unable to read a camera frame.")
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
        previous_timestamp = timestamp
        result = landmarker.detect_for_video(image, timestamp)
        points = ()
        if result.hand_world_landmarks and result.hand_landmarks:
            points = tuple((p.x, p.y, p.z) for p in result.hand_world_landmarks[0])
            height, width = frame.shape[:2]
            pixels = [(int(p.x * width), int(p.y * height)) for p in result.hand_landmarks[0]]
            for chain in CONNECTIONS:
                for start, end in zip(chain, chain[1:], strict=False):
                    cv2.line(frame, pixels[start], pixels[end], (92, 217, 152), 2)
            for pixel in pixels:
                cv2.circle(frame, pixel, 4, (255, 255, 255), -1)
        yield HandFrame(frame, points, timestamp)


@contextmanager
def open_hand_camera(camera_index: int, model: Path) -> Iterator[Iterator[HandFrame]]:
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Unable to open camera {camera_index}.")
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            yield _frames(camera, landmarker)
    finally:
        camera.release()
        cv2.destroyAllWindows()


def show_frame(window: str, frame: np.ndarray, lines: tuple[str, ...]) -> int | None:
    """Display status text and return the key pressed, or None when closed."""
    for index, line in enumerate(lines):
        position = (12, 28 + index * 30)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.imshow(window, frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        return key
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return None
    return key if visible else None
