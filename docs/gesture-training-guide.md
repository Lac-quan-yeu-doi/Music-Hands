# Gesture classifier training guide

This guide covers the full data collection, training, validation and live evaluation process for the initial five-label gesture classifier. Read the [mapping reference](chord-mapping.md) before recording data and the [recognition design](gesture-recognition-design.md) for the model architecture.

The [guided dataset pipeline](project-architecture.md#guided-dataset-collection)
describes the broader workflow. Use guided collection for images and landmarks,
or use the manual collector below for landmark-only datasets.

## Guided image collection

Run from the repository root after installing dependencies and the Hand
Landmarker model. The default target is five takes of 30 images for each of the
ten poses on each hand.

```powershell
uv run msh data collect
```

For a short trial, capture three images of the left-hand D pose.

```powershell
uv run msh data collect --hand left --pose count_2 --takes 1 --samples 3
```

1. Hold the requested hand in the camera and match the translucent hand
   silhouette. The landmarks turn green and the status reads
   `Ready - press Space` when the hand can be sampled. Otherwise the status
   explains what to fix, such as showing the other hand, keeping only one hand
   in view or moving the whole hand inside the frame.
2. Press Space when ready. The collector counts down for one second and samples
   valid frames at least 100 ms apart. It pauses when the requested hand is
   absent, cropped, too small or accompanied by another detected hand. Space
   shows the reason it cannot start when the hand is not ready. Press `M`
   before capture (or pass `--mirror-input`) if your webcam already mirrors
   its raw video feed and left/right detection appears swapped.
3. Inspect the recorded frames in the live side panel and the multi-frame
   review contact sheet. Press Enter to save the take or R to retry.
4. Use N before capture to skip a target for this session. Q or Esc quits
   without saving an unfinished or unconfirmed take.
5. Browse all saved takes and recorded hand images at any time with:

```powershell
uv run msh data inspect
```

By default, the collector saves to `artifacts/datasets/chord-poses/` and
prints the resolved directory at startup. Takes appear there only after you
confirm them with Enter.
Each accepted take contains numbered PNG hand crops and a `samples.jsonl`
manifest with the pose label, anatomical hand, take and session identifiers,
timestamps and world landmarks. The visible guide, landmarks and status text
stay out of saved images. Captures use a mirrored preview and matching crop.
MediaPipe detects handedness on the unmirrored camera frame, so the requested
hand matches your anatomical hand. Hand
labels and landmark metadata come from the requested pose and the detected
hand. See the [MediaPipe Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python).

Repeat the command with the same dataset and target counts to resume. Saved
takes count toward the target for each hand and pose. Use `--dataset` to select
a separate collection, or increase `--takes` to add examples to an existing one.
Use `--camera` or `--model` if your camera or model path differs.

The existing landmark trainer accepts the guided dataset directory directly
once all ten pose labels have enough independent takes.

```powershell
uv run music-hands-train --dataset artifacts/datasets/chord-poses --output artifacts/chord_poses_classifier.json --report artifacts/chord_poses_report.json --gestures count_1 count_2 count_3 count_4 count_5 pinch_index pinch_middle pinch_ring pinch_pinky
```

## Collect your own gestures

For the approved two-hand chord design, see the
[physical gesture vocabulary](chord-mapping.md#physical-gesture-vocabulary) and
[first collection session](chord-mapping.md#first-collection-session).
Collect both hands individually using the same pose labels. The current
single-hand application can validate the resulting classifier using the
starter chord bank.

Choose names for the hand poses you want to recognize. For example, use
`gesture_1`, `gesture_2`, `gesture_3`, and `gesture_4`. You can choose one to nine
unique names. The collector automatically adds the neutral `none` class.

Start the collector from `code/` in PowerShell.

```powershell
.\.venv\Scripts\music-hands-collect.exe --gestures gesture_1 gesture_2 gesture_3 gesture_4
```

Press `1` through `4` to select a gesture, make your chosen pose, and press
Space. Hold the pose until the take is saved. Press `0` to collect neutral
poses. Record at least two independent takes per label, preferably ten.
Use the same names whenever you resume this dataset. Use `--dataset` to start
a different collection with different labels.

Train the classifier with the same names used during collection.

```powershell
.\.venv\Scripts\music-hands-train.exe --gestures gesture_1 gesture_2 gesture_3 gesture_4
```

The classifier recognizes the collected gesture names and includes the neutral
class. The training report measures recognition of those gesture names.

### Assign chords after collection

Create `artifacts/gesture_mapping.json` using the collected gesture names as
keys. The following example assigns the four original chords to the collected
gesture names.

```json
{
  "gesture_1": "C",
  "gesture_2": "G",
  "gesture_3": "Am",
  "gesture_4": "F"
}
```

A chord beyond the original four can be specified with its name and three
notes, for example `{"name": "Dm", "notes": ["D", "F", "A"]}`. Omit a gesture
from the mapping to allow recognizing it without selecting a chord. `none`
always selects no chord.

Run live recognition using the saved classifier and mapping.

```powershell
.\.venv\Scripts\music-hands.exe --classifier artifacts/chord_classifier.json --mapping artifacts/gesture_mapping.json
```

Edit the mapping and restart the application whenever you want to change a
chord assignment. The same dataset and trained classifier can be reused.

## 1. Prepare the environment

Open PowerShell in the `code/` project root. The project's virtual environment and Hand Landmarker model should be available in `.venv/` and `models/` respectively. For a fresh installation, follow the setup instructions in the [project README](../README.md).

Verify the collector and trainer are available.

```powershell
.\.venv\Scripts\music-hands-collect.exe --help
.\.venv\Scripts\music-hands-train.exe --help
```

Place the camera above or facing the desk so that the full hand, including the wrist and all fingertips, is visible. Use comfortable hand positions and keep the camera stable. If multiple cameras are connected, use `--camera 1` or another appropriate device index.

## 2. Collect labeled data

Start the collector.

```powershell
.\.venv\Scripts\music-hands-collect.exe
```

### Collector controls

| Key | Action |
| --- | --- |
| `1` | Select `C` |
| `2` | Select `G` |
| `3` | Select `Am` |
| `4` | Select `F` |
| `0` | Select `none` |
| `Space` | Start a capture take |
| `X` | Cancel the active take |
| `Q` or `Esc` | Exit the collector |

### Capture protocol

1. Choose a chord label using the corresponding key.
2. Form the gesture described in the [mapping reference](chord-mapping.md).
3. Press Space and hold the gesture while making small natural movements.
4. Wait for confirmation that the take is saved, then relax or move the hand before recording the next take.
5. Repeat for every class, including the `none` class.

Each completed take contains 30 valid frames by default, recorded at least 100 ms apart, and is assigned a unique take identifier. A complete take normally takes about three seconds. If tracking is lost, collection waits for valid landmarks again. Incomplete takes are discarded when canceled or the collector is closed.

### Initial collection target

Two distinct takes per label are needed for the trainer to create both training and validation data. The following is a recommended starting target for a useful initial experiment. It can be extended as needed.

| Label | Takes | Samples per take | Total samples |
| --- | --- | --- | --- |
| C | 10 | 30 | 300 |
| G | 10 | 30 | 300 |
| Am | 10 | 30 | 300 |
| F | 10 | 30 | 300 |
| none | 10 | 30 | 300 |
| **Total** | **50** | **30** | **1,500** |

Vary the hand's angle, distance from the camera, location in the frame and finger spacing between takes. Include normal hand poses and transitions among the neutral examples. For ambiguous poses, choose `none` intentionally. Collect additional sessions if the recognition should generalize to different lighting, other hand positions or both hands individually.

Keep the label consistent within a take. Do not switch chords during an active chord take. Use `X` to discard the take if the gesture changes or was recorded under the wrong label. The neutral class requires a visible hand. Frames without a detected hand are handled by the runtime and are skipped by the collector.

### Dataset format

Completed takes are appended to `artifacts/gesture_samples.jsonl`. Each line contains a sample with the following fields.

| Field | Type | Description |
| --- | --- | --- |
| `label` | String | One of `C`, `G`, `Am`, `F`, `none` |
| `take` | String | Unique identifier shared by all frames in the same capture take |
| `landmarks` | Array of 21 coordinate triplets | MediaPipe world landmarks in landmark index order |

The saved dataset contains hand coordinates and labels. Camera image files are not saved. Capture can be resumed in another session, and completed takes are appended to the same file.

Use `--samples-per-take` to change the number of frames per take and `--dataset` to select a different file.

## 3. Train and validate

To train on the saved split from preprocessing, pass its JSON or JSONL
output to `msh train run`.

```powershell
uv run msh data preprocess artifacts/gesture_samples.jsonl --output artifacts/processed/dataset.json
uv run msh train run --dataset artifacts/processed/dataset.json --run-id first-run
uv run msh model activate first-run
```

For a custom pose vocabulary, pass the same `--gestures` names used in
collection to preprocessing. The trainer reads the labels and split from
the processed data. Set `--seed` and `--validation-fraction` in the
preprocessing step to change the split. Training reports classifier metrics
for the held-out takes. Geometry baseline metrics require raw landmarks.

After collecting examples for every class, run the trainer.

```powershell
.\.venv\Scripts\music-hands-train.exe
```

For a repeatable first run, the default settings use a validation fraction of `0.2`, split seed `42` and confidence threshold `0.65`. Entire capture takes stay in a single split, ensuring adjacent frames of a take are kept together. With ten takes per label, approximately eight per label will be used for training and two for validation.

The training command reports learned-classifier macro F1 and geometry-baseline macro F1. It writes the following files under the ignored `artifacts/` directory in `code/`.

| Artifact | Purpose |
| --- | --- |
| `artifacts/gesture_samples.jsonl` | Original labeled samples |
| `artifacts/chord_classifier.json` | Trained classifier, label order and feature version |
| `artifacts/chord_training_report.json` | Split details, class counts and evaluation metrics |

For experiments, `--dataset`, `--output` and `--report` allow different paths. `--validation-fraction` controls the held-out fraction. `--seed` controls reproducibility of the take split. Rerunning the command with default paths overwrites the previous classifier and report while preserving the original dataset.

## 4. Interpret the evaluation report

The learned classifier and geometry recognizer are evaluated against the same ground-truth labels.

| Metric | What to look for |
| --- | --- |
| Accuracy | Overall fraction of correctly classified validation samples |
| Macro F1 | Average of each class's F1 score, giving equal weight to all classes |
| Precision | How often predictions of a specific chord are correct |
| Recall | How often examples of a given chord are recognized correctly |
| Confusion matrix | Rows represent expected labels and columns predicted labels, in the report's `labels` order |

Pay particular attention to chord-to-chord mistakes and `none` samples incorrectly classified as chords, since those errors may produce unwanted notes when audio is introduced. Compare both recognition methods and inspect the per-label results before choosing a model for live use.

## 5. Evaluate live recognition

Launch the application with the trained classifier.

```powershell
.\.venv\Scripts\music-hands.exe --classifier artifacts/chord_classifier.json
```

Try all four chords separately and in the sequence `C`, `G`, `Am`, `F`. Observe the chord and confidence shown in the camera preview. Release the pinch, hold a neutral pose, make quick transitions and briefly move the hand out of the camera view. Verify the mapping, note output and that the active chord returns to `None` as appropriate.

Use a fresh capture session for an honest real-world check. Compare the same gestures in the geometry baseline by running the application without `--classifier`.

For a live test with audio, activate your trained model and use the mapping
for its pose labels. For the guided collection vocabulary, run:

```powershell
uv run msh play --mapping docs/chord-bank-c-major.json
```

Try a steady pose, a second pose, neutral, and then move your hand out of
frame. The chord should sustain while held, change with the stable pose, and
release on neutral or tracking loss. The selected instrument's release time
controls the fade. Audio config duration applies to the separate audio test.

The confidence decision threshold can be adjusted using `--min-confidence`, and the stabilization delay using `--stable-ms`. The model's class probability is an estimate of its confidence. Confirm actual behavior using the held-out data and live tests.

## 6. Refine the classifier

If a chord is confused with another, capture additional takes of both gestures in the positions that caused the confusion. Add difficult neutral examples when the app falsely recognizes chords during transitions. Retrain on the expanded dataset and compare the new held-out results with the previous report. Preserve experimental reports using different `--report` paths when comparing runs.

Use the same validation seed when comparing results with the same dataset. Adding takes can change the split, so a separate fresh test session is useful for comparisons after expanding the data.

The implementation has passed synthetic training tests. Actual accuracy, false-positive rates and gesture transition latency will be measured after the first real collection session. The audio plugin remains a later development stage.
