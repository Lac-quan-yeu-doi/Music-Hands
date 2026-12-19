"""Capture a live camera feed and display recognized chords."""

import argparse
import time
from pathlib import Path

from music_hands.chords import CHORDS, chord_for_gesture
from music_hands.gestures import Gesture, GestureStabilizer, recognize_pinch

WINDOW = "Music Hands - Chord Recognition"
CONNECTIONS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16),
    (13, 17, 18, 19, 20),
    (0, 17),
)


def run(camera_index: int, model: Path, threshold: float, stable_ms: int) -> None:
    import cv2
    import mediapipe as mp

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    stabilizer = GestureStabilizer(stable_ms)
    previous_gesture: Gesture | None = None
    previous_timestamp = -1
    camera = cv2.VideoCapture(camera_index)

    try:
        if not camera.isOpened():
            raise RuntimeError(f"Unable to open camera {camera_index}.")
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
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
                tracked = bool(result.hand_world_landmarks and result.hand_landmarks)

                if tracked:
                    points = [(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]]
                    gesture = stabilizer.update(recognize_pinch(points, threshold), timestamp)
                    height, width = frame.shape[:2]
                    pixels = [
                        (int(p.x * width), int(p.y * height)) for p in result.hand_landmarks[0]
                    ]
                    for chain in CONNECTIONS:
                        for start, end in zip(chain, chain[1:], strict=False):
                            cv2.line(frame, pixels[start], pixels[end], (92, 217, 152), 2)
                    for pixel in pixels:
                        cv2.circle(frame, pixel, 4, (255, 255, 255), -1)
                else:
                    stabilizer.reset()
                    gesture = None

                chord = chord_for_gesture(gesture)
                chord_text = f"{chord.name}  {' '.join(chord.notes)}" if chord else "None"
                if gesture != previous_gesture:
                    print(f"Chord: {chord_text}", flush=True)
                    previous_gesture = gesture

                status = "Hand detected" if tracked else "Show one hand to the camera"
                legend = "  |  ".join(f"{g.value.split()[0]}: {c.name}" for g, c in CHORDS.items())
                gesture_text = gesture.value if gesture else "None"
                lines = (
                    status,
                    f"Gesture: {gesture_text}",
                    f"Chord: {chord_text}",
                    legend,
                    "Q / Esc: quit",
                )
                for index, line in enumerate(lines):
                    position = (12, 28 + index * 30)
                    cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                    cv2.putText(
                        frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1
                    )

                cv2.imshow(WINDOW, frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--pinch-threshold", type=float, default=0.25)
    parser.add_argument("--stable-ms", type=int, default=120)
    args = parser.parse_args()
    if not 0 < args.pinch_threshold <= 1:
        parser.error("--pinch-threshold must be greater than 0 and at most 1")
    if args.stable_ms < 0:
        parser.error("--stable-ms must be nonnegative")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}. See README.md for setup instructions.")
    try:
        run(args.camera, args.model, args.pinch_threshold, args.stable_ms)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
