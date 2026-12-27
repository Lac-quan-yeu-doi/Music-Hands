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
    image_points: tuple[tuple[float, float], ...] = ()
    hand: str | None = None
    hand_count: int = 1


@dataclass
class TwoHandFrame:
    """Camera frame with independent anatomical left and right hand landmarks."""

    image: np.ndarray
    timestamp: int
    left_points: tuple[Point, ...] = ()
    right_points: tuple[Point, ...] = ()
    left_image_points: tuple[tuple[float, float], ...] = ()
    right_image_points: tuple[tuple[float, float], ...] = ()
    hand_count: int = 0


def _frames(
    camera: cv2.VideoCapture,
    landmarker: mp.tasks.vision.HandLandmarker,
    annotate: bool,
    mirror_input: bool = False,
) -> Iterator[HandFrame]:
    previous_timestamp = -1
    while True:
        success, raw = camera.read()
        if not success:
            raise RuntimeError("Unable to read a camera frame.")
        # MediaPipe reports anatomical handedness for unmirrored images, so detect
        # before mirroring the preview and mirror the image coordinates afterwards.
        unmirrored = cv2.flip(raw, 1) if mirror_input else raw
        rgb = cv2.cvtColor(unmirrored, cv2.COLOR_BGR2RGB)
        frame = raw.copy() if mirror_input else cv2.flip(raw, 1)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
        previous_timestamp = timestamp
        result = landmarker.detect_for_video(image, timestamp)
        hand_count = len(result.hand_landmarks)
        if len(result.hand_world_landmarks) != 1 or hand_count != 1:
            yield HandFrame(frame, (), timestamp, hand_count=hand_count)
            continue
        points = tuple((p.x, p.y, p.z) for p in result.hand_world_landmarks[0])
        image_points = tuple((1 - p.x, p.y) for p in result.hand_landmarks[0])
        hand = None
        if result.handedness and result.handedness[0]:
            name = result.handedness[0][0].category_name
            hand = name.lower() if name else None
        if annotate:
            draw_landmarks(frame, image_points)
        yield HandFrame(frame, points, timestamp, image_points, hand)


def _two_hand_frames(
    camera: cv2.VideoCapture,
    landmarker: mp.tasks.vision.HandLandmarker,
    annotate: bool,
    mirror_input: bool = False,
) -> Iterator[TwoHandFrame]:
    previous_timestamp = -1
    while True:
        success, raw = camera.read()
        if not success:
            raise RuntimeError("Unable to read a camera frame.")
        unmirrored = cv2.flip(raw, 1) if mirror_input else raw
        rgb = cv2.cvtColor(unmirrored, cv2.COLOR_BGR2RGB)
        frame = raw.copy() if mirror_input else cv2.flip(raw, 1)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(previous_timestamp + 1, time.monotonic_ns() // 1_000_000)
        previous_timestamp = timestamp
        result = landmarker.detect_for_video(image, timestamp)
        hand_count = len(result.hand_landmarks)

        left_points: tuple[Point, ...] = ()
        right_points: tuple[Point, ...] = ()
        left_image_points: tuple[tuple[float, float], ...] = ()
        right_image_points: tuple[tuple[float, float], ...] = ()

        for world_lms, image_lms, handedness in zip(
            result.hand_world_landmarks,
            result.hand_landmarks,
            result.handedness,
            strict=False,
        ):
            hand = handedness[0].category_name.lower() if handedness else None
            points = tuple((p.x, p.y, p.z) for p in world_lms)
            image_points = tuple((1 - p.x, p.y) for p in image_lms)
            if hand == "left" and not left_points:
                left_points = points
                left_image_points = image_points
                if annotate:
                    draw_landmarks(frame, image_points, color=(92, 217, 152))
            elif hand == "right" and not right_points:
                right_points = points
                right_image_points = image_points
                if annotate:
                    draw_landmarks(frame, image_points, color=(217, 152, 92))

        yield TwoHandFrame(
            image=frame,
            timestamp=timestamp,
            left_points=left_points,
            right_points=right_points,
            left_image_points=left_image_points,
            right_image_points=right_image_points,
            hand_count=hand_count,
        )


def draw_landmarks(
    frame: np.ndarray,
    image_points: tuple[tuple[float, float], ...],
    color: tuple[int, int, int] = (92, 217, 152),
) -> None:
    height, width = frame.shape[:2]
    pixels = [(int(x * width), int(y * height)) for x, y in image_points]
    for chain in CONNECTIONS:
        for start, end in zip(chain, chain[1:], strict=False):
            cv2.line(frame, pixels[start], pixels[end], color, 2, cv2.LINE_AA)
    for pixel in pixels:
        cv2.circle(frame, pixel, 4, (255, 255, 255), -1, cv2.LINE_AA)


@contextmanager
def open_hand_camera(
    camera_index: int,
    model: Path,
    *,
    annotate: bool = True,
    reject_multiple: bool = False,
    mirror_input: bool = False,
) -> Iterator[Iterator[HandFrame]]:
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2 if reject_multiple else 1,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Unable to open camera {camera_index}.")
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            yield _frames(camera, landmarker, annotate, mirror_input=mirror_input)
    finally:
        camera.release()
        cv2.destroyAllWindows()


@contextmanager
def open_two_hand_camera(
    camera_index: int,
    model: Path,
    *,
    annotate: bool = True,
    mirror_input: bool = False,
) -> Iterator[Iterator[TwoHandFrame]]:
    """Open a camera stream that detects up to two anatomical hands per frame."""
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Unable to open camera {camera_index}.")
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            yield _two_hand_frames(camera, landmarker, annotate, mirror_input=mirror_input)
    finally:
        camera.release()
        cv2.destroyAllWindows()


def normalize_key(key: int | None) -> int | None:
    """Fold ASCII uppercase letters to lowercase so Caps Lock or Shift works."""
    if key is not None and ord("A") <= key <= ord("Z"):
        return key + 32
    return key


def show_frame(window: str, frame: np.ndarray, lines: tuple[str, ...]) -> int | None:
    """Display status text and return the key pressed, or None when closed."""
    for index, line in enumerate(lines):
        position = (12, 28 + index * 30)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.imshow(window, frame)
    key = normalize_key(cv2.waitKey(1) & 0xFF)
    if key in (ord("q"), 27):
        return key
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return None
    return key if visible else None
