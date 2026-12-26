# Music Hands

Music Hands is a desk-based musical gesture recognition project. Its first
stage detects a single hand and converts fingertip gestures into chords.

## Current stage

Recognize a pinch between the thumb and one other fingertip. The output
is the chord name and its three notes, with a live camera preview.

Use one visible hand and keep the other fingertips separated. No chord is
selected when the hand is absent or there is no stable pinch.

With a trained classifier, `msh play` connects live single-hand recognition
to a virtual instrument.

The approved [two-hand chord design](docs/chord-mapping.md#two-hand-chord-instrument-approved-design)
uses nine active poses on each hand to select 81 chords without relying on
hand position. Two-hand recognition and playback are planned development stages.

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

### Play chords with the webcam

Activate a trained model with `msh model activate` first. For a model trained
on the guided collector's nine active poses, use the included chord bank.

```powershell
uv run msh play --mapping docs/chord-bank-c-major.json
```

Show one hand and hold a pose to sustain its chord. Relax into neutral or
move your hand out of the frame to release it. Press Q or Esc to quit.
Use `--classifier` to choose a different model file, or `--audio-config`
to load instrument, volume and device settings from `msh audio configure`.

## Documentation

The [project architecture](docs/project-architecture.md) records the approved
modular task structure, planned `msh` CLI, guided collection pipeline and
audio/external-instrument integration design.

To collect your own gestures before assigning chords, follow the
[custom gesture workflow](docs/gesture-training-guide.md#collect-your-own-gestures).
Gesture names can be reused when chord assignments change.

### Collect hand images

After setup, launch the guided image collector from the repository root.

```powershell
uv run msh data collect
```

To check one pose first, use `uv run msh data collect --hand left --pose count_2 --takes 1 --samples 3`.
Follow the on-screen hand-shape guide, press Space to capture, then Enter to
save the reviewed take. See the [image collection guide](docs/gesture-training-guide.md#guided-image-collection)
for controls, output files and resuming.

Run project commands from `code/`. Generated data and models default to its
ignored `artifacts/` directory. Custom output paths must resolve inside `code/`.

- [Gesture-to-chord mapping](docs/chord-mapping.md) — all gestures and their musical meanings.
- [Gesture recognition design](docs/gesture-recognition-design.md) — detector, features, classifier and runtime architecture.
- [Gesture training guide](docs/gesture-training-guide.md) — labeled data collection, training, evaluation and refinement.

Start with the mapping reference before collecting the first training dataset.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for linting, tests and commit guidelines.

## Roadmap

- **Stage 1** - Shared core, task packages, `msh` CLI and mapping configuration.
- **Stage 2** - Guided dataset collection, labeling, preprocessing and validation.
- **Stage 3** - Configurable training, model management and recognition testing.
- **Stage 4** - Two-hand recognition and chord mapping.
- **Stage 5** - Virtual instrument audio, external interfaces and integrated tests.
- **Stage 6** - Live performance, session recording and additional instrument support.
