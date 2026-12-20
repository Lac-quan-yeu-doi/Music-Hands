# Music Hands

Music Hands is a desk-based musical gesture recognition project. Its first
stage detects a single hand and converts fingertip gestures into chords.

## Current stage

Recognize a pinch between the thumb and one other fingertip. The output
is the chord name and its three notes, with a live camera preview.

| Gesture | Chord | Notes |
| --- | --- | --- |
| Thumb + index | C | C E G |
| Thumb + middle | G | G B D |
| Thumb + ring | Am | A C E |
| Thumb + pinky | F | F A C |

Use one visible hand and keep the other fingertips separated. No chord is
selected when the hand is absent or there is no stable pinch.

Audio synthesis, performance controls and MIDI are future stages.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
the following commands from the repository root in PowerShell.

```powershell
uv sync
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile models/hand_landmarker.task
uv run music-hands
```

If the local virtual environment and model are already set up, launch directly
from the repository root with `.\.venv\Scripts\music-hands.exe`.

The detection model is provided by Google's
[MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python).
Position the camera to see your hand on or above the desk. Press `Q` or
`Esc` to exit the preview.

To choose a different camera or adjust sensitivity, run the following.

```powershell
uv run music-hands --camera 1 --pinch-threshold 0.25 --stable-ms 120
```

`--model` accepts a different path to the Hand Landmarker model.

## Train your gesture recognizer

The pretrained MediaPipe model provides 21 hand landmarks. The trainable
classifier learns the chord for each hand configuration from examples you
label. The existing geometric recognizer is available as a baseline.

### 1. Collect labeled examples

Run the collector from `code/`, the project root.

```powershell
uv run music-hands-collect
```

| Key | Label | Pose |
| --- | --- | --- |
| `1` | C | Thumb + index |
| `2` | G | Thumb + middle |
| `3` | Am | Thumb + ring |
| `4` | F | Thumb + pinky |
| `0` | none | Relaxed hand, open hand, fist or unclear gesture |

Select a label, form the pose and press Space. Each take captures 30 tracked
frames by default. Change your hand angle, position, distance and finger
spacing between takes. Collect at least two independent takes per label,
preferably 10 or more, and include realistic transition poses for `none`.
Press `X` to cancel the current take or `Q` to exit. Completed takes append
to `../artifacts/gesture_samples.jsonl`. The file contains landmarks and
labels, with no camera images.

### 2. Train and evaluate

```powershell
uv run music-hands-train
```

The trainer computes palm-normalized 3D landmark distances and trains a
multiclass logistic regression classifier. Whole capture takes are held out
for validation to avoid leaking neighboring frames between splits.

The output in `../artifacts/` includes `chord_classifier.json` and
`chord_training_report.json`. The report compares the classifier and geometry
baseline on the same held-out examples, including accuracy, macro F1 and a
confusion matrix. Collect additional takes and rerun training to refine the
classifier. Test generalization using new sessions and hand positions.

### 3. Test the learned classifier

```powershell
uv run music-hands --classifier ../artifacts/chord_classifier.json
```

Low-confidence predictions return no chord. Adjust `--min-confidence`
(default `0.65`) and compare the classifier with the original geometry mode.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for linting, tests and commit guidelines.

## Roadmap

- **Stage 1** - Hand gesture recognition and chord mapping.
- **Stage 2** - Audio plugin and chord playback.
- **Stage 3** - Two-hand performance and timing.
- **Stage 4** - Expression, instrument options and MIDI.
