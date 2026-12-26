# Gesture recognition design

## Objective

Recognize a single hand in a desk-facing camera, classify its gesture and return the associated musical chord. This stage establishes the recognition and chord output used by the future audio plugin.

The current mapping contains four chords and a neutral class. See the [current four-chord mapping](chord-mapping.md#current-four-chord-implementation) and the [starter chord bank](chord-mapping.md#starter-chord-bank). The approved [two-hand chord design](chord-mapping.md#two-hand-chord-instrument-approved-design) uses only simultaneous hand shapes. The left hand selects a chord family and the right hand selects its variation, giving 81 chord combinations from nine active poses on each hand.

The [project architecture](project-architecture.md) describes how this recognition
pipeline will be shared by the data, training, testing and performance tasks,
and how musical events will connect to internal audio and external instruments.

## System architecture

```mermaid
flowchart LR
    A[Camera frame] --> B[MediaPipe Hand Landmarker]
    B --> C[21 world landmarks]
    C --> D[Normalized landmark features]
    D --> E[Learned chord classifier]
    C --> F[Geometry baseline]
    E --> G[Gesture stabilization]
    F --> G
    G --> H[Chord mapping]
    H --> I[Chord name and notes]
```

| Component | Responsibility | Implementation |
| --- | --- | --- |
| Camera and hand detection | Acquire frames, locate one hand and draw landmarks | [`camera.py`](../src/music_hands/camera.py) |
| Geometry baseline | Detect a single thumb-to-fingertip pinch | [`gestures.py`](../src/music_hands/gestures.py) |
| Feature extraction and inference | Calculate normalized distances and predict a label with confidence | [`classifier.py`](../src/music_hands/classifier.py) |
| Chord mapping | Resolve gestures into chord names and note tuples | [`chords.py`](../src/music_hands/chords.py) |
| Data collection | Capture manually labeled hand landmark sequences | [`collect.py`](../src/music_hands/collect.py) |
| Dataset processing | Store samples and split capture takes | [`dataset.py`](../src/music_hands/dataset.py) |
| Training and evaluation | Fit a classifier and compare it against the geometry baseline | [`train.py`](../src/music_hands/train.py) |
| Live recognition | Display the stabilized gesture and chord output | [`app.py`](../src/music_hands/app.py) |

## Hand detection and features

The pretrained [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python) runs in video mode with `num_hands=1`. The camera preview uses image coordinates, and the recognition logic uses 21 world landmarks, each containing `x`, `y` and `z` coordinates.

The relevant fingertips and palm reference points are as follows.

| Landmark index | Meaning |
| --- | --- |
| 0 | Wrist |
| 4 | Thumb tip |
| 5 | Index finger base (MCP joint) |
| 8 | Index fingertip |
| 9 | Middle finger base (MCP joint) |
| 12 | Middle fingertip |
| 16 | Ring fingertip |
| 17 | Pinky finger base (MCP joint) |
| 20 | Pinky fingertip |

The classifier calculates 210 pairwise Euclidean distances from the 21 landmarks. It divides each distance by the mean of the wrist-to-middle-base distance and index-base-to-pinky-base distance.

```text
palm_scale = (distance(0, 9) + distance(5, 17)) / 2
feature(i, j) = distance(i, j) / palm_scale, for every i < j
number_of_features = 21 * 20 / 2 = 210
```

These features are invariant to translation, rotation, uniform scaling and reflection of the landmark coordinates. Tracking errors, severe occlusion and inaccurate landmark depth may still affect recognition.

## Classifier and training

The Hand Landmarker provides a fixed, pretrained landmark extractor. The five-class logistic regression classifier is trained on labeled landmark features. Its classes are `C`, `G`, `Am`, `F` and `none`.

1. Collect manually labeled examples with the data collector.
2. Extract the 210 features from each valid sample.
3. Split samples by independent capture take for each label.
4. Fit a standard scaler on training features and train multiclass logistic regression with balanced class weights.
5. Evaluate the learned classifier and geometry baseline using the same held-out takes.
6. Fold the scaler into the learned weights and export the classifier as JSON for runtime inference.

The model artifact is compatible with the feature definition `palm-normalized-pairwise-distances-v1`. It contains label order, learned coefficients and intercepts. No serialized Python executable objects are required for inference.

Custom gesture collections can specify up to nine named gestures plus `none`.
Their classifier predicts gesture names, and the optional runtime JSON mapping
assigns those names to chords. The geometry baseline is evaluated for the
original chord labels.

For the approved two-hand design, collect the nine shape labels and neutral
pose on both hands individually. The future runtime will identify anatomical
left and right hands, classify their shapes independently and resolve the pair
into the full chord using the agreed formulas. The normalized distance features
allow the musical mapping to be independent of hand position and orientation.

Further refinement uses additional representative examples and retraining. The MediaPipe detector weights are kept fixed during this process.

## Runtime behavior

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--pinch-threshold` | `0.25` | Maximum normalized thumb-to-fingertip distance for geometry mode |
| `--min-confidence` | `0.65` | Minimum predicted class probability for accepting a learned prediction |
| `--stable-ms` | `120` | Time a candidate must remain consistent before becoming active |

If the learned model assigns a class probability below the confidence threshold, the candidate is `none`. Geometry mode rejects zero and multiple simultaneous pinches. A gesture change, including the neutral state, must remain stable for the configured duration. During a short transition, the previously accepted chord remains active. Losing hand tracking clears the chord immediately.

The runtime resolves accepted gestures into a chord name and its three notes.
The preview displays the chord and prints changes to the console.
`msh play` also sends chord changes to a continuous audio stream. The stream
sustains a stable chord until it changes, becomes neutral, or the hand is
lost. Unqualified note names use octave 4.

## Current validation and limitations

Automated tests cover gesture mapping, feature extraction, stabilization, sample collection, held-out splitting, classifier training and model loading. Initial training tests use synthetic landmarks. Real-world classification accuracy and performance will be established using captured webcam examples in the [training guide](gesture-training-guide.md).
