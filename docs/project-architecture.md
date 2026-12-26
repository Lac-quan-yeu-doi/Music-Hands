# Music Hands project architecture

## Design objective

Music Hands is a modular musical gesture instrument with a unified installed
command named `msh`. It will recognize the approved two-hand chord vocabulary,
play virtual instruments and communicate with compatible external instruments.

The approved [chord mapping](chord-mapping.md#two-hand-chord-instrument-approved-design)
uses only the left-hand and right-hand shapes for musical selection. The
dataset collector will display hand-shape guides to help record examples.

This document describes the agreed target architecture. The current code
supports single-hand recognition, classifier training and chord display.
Guided image collection is available as `msh data collect`. The `msh play`
task connects the existing single-hand preview to a streaming audio output.
Live two-hand recognition and MIDI performance remain planned.

## Architecture pattern

Use a shared functional core and task-oriented workflow packages. The core
contains reusable models, processing functions, hardware adapters and
storage. Tasks orchestrate workflows, configuration, presentation and user
interaction. The CLI dispatches commands to the appropriate task.

```mermaid
flowchart TD
    CLI[msh CLI] --> Tasks[Task groups]
    Tasks --> Core[Shared Music Hands core]
    Config[Versioned configuration] --> Tasks
    Tasks --> Artifacts[Datasets, models and reports]
    Core --> Camera[Camera and landmark detection]
    Core --> Outputs[Audio and external output adapters]
```

Dependencies point from tasks toward the core. The core has no dependency on
task workflows or the CLI. Tasks exchange data through documented schemas,
artifacts and shared functions. The same detector, classifier and output
adapters are reusable by the performance and testing tasks.

## Source organization

The task packages live within `src/music_hands/` so they can be installed
together with the CLI. The following tree represents the target layout, with
initial modules shown for each responsibility. Introduce modules when
their corresponding workflows are implemented.

```text
code/
├── src/music_hands/
│   ├── cli.py
│   ├── core/
│   │   ├── camera.py
│   │   ├── gestures.py
│   │   ├── features.py
│   │   ├── dataset.py
│   │   ├── classifier.py
│   │   ├── chords.py
│   │   ├── events.py
│   │   └── outputs/
│   │       ├── audio.py
│   │       ├── midi.py
│   │       └── router.py
│   └── tasks/
│       ├── data/
│       │   ├── collect.py
│       │   ├── label.py
│       │   ├── preprocess.py
│       │   ├── validate.py
│       │   └── templates/
│       ├── training/
│       │   ├── pipeline.py
│       │   └── evaluate.py
│       ├── testing/
│       │   ├── recognition.py
│       │   ├── mapping.py
│       │   ├── audio.py
│       │   ├── interface.py
│       │   └── pipeline.py
│       ├── mapping/
│       ├── model/
│       ├── device/
│       ├── audio/
│       ├── interface/
│       └── performance/
│           ├── play.py
│           └── record.py
├── configs/
│   ├── gesture_mapping.toml
│   ├── collection.toml
│   ├── training.toml
│   ├── audio.toml
│   ├── interface.toml
│   └── performance.toml
├── tests/
├── docs/
└── pyproject.toml
```

The current live preview in `app.py` belongs in
`tasks/performance/play.py` when the source is reorganized. Its shared
recognition and mapping operations belong in the core.

## Task groups

| Group | Responsibility |
| --- | --- |
| Data | Guided collection, labeling, inspection, preprocessing and dataset validation |
| Training | Training configuration, fitting, evaluation and experiment comparison |
| Testing | Functional checks of components and end-to-end musical output |
| Mapping | Manage and validate gesture-to-chord assignments |
| Model | Manage versions, inspect metadata and select trained models |
| Device | Discover and configure cameras, audio devices and supported hardware |
| Audio | Configure virtual instruments, synthesis, samples and local audio output |
| Interface | Manage external instrument and software connections, protocols and routing |
| Performance | Coordinate real-time gesture recognition, playback and session recording |

The testing group owns recognition, mapping, audio, interface and integrated
pipeline checks. The existing `tests/` directory remains the automated Python
test suite for source development.

## Unified CLI

The installed command will be `msh`, registered in `pyproject.toml` and routed
through `music_hands.cli:main`. Nested subcommands reflect the task groups.
`msh play` is the shorthand for the performance playback task.

| Command | Purpose |
| --- | --- |
| `msh data collect` | Launch guided collection |
| `msh data label` | Review, correct or reject captured takes |
| `msh data inspect` | Inspect progress and label distribution |
| `msh data preprocess` | Prepare a processed dataset |
| `msh data validate` | Check dataset quality and consistency |
| `msh train run` | Execute a configured training run |
| `msh train evaluate` | Evaluate a trained model |
| `msh train compare` | Compare training runs |
| `msh test recognition` | Check live pose recognition |
| `msh test mapping` | Verify chord calculations from pose pairs |
| `msh test audio` | Test virtual instrument playback |
| `msh test interface` | Test an external instrument connection |
| `msh test pipeline --output audio` | Check recognition through virtual instrument output |
| `msh test pipeline --output midi` | Check recognition through MIDI output |
| `msh mapping show` | Display the active musical mapping |
| `msh mapping validate` | Validate a mapping configuration |
| `msh model list` | List available trained models |
| `msh model activate` | Select a model for use at runtime |
| `msh device list` | Discover available hardware |
| `msh audio instruments` | List virtual instruments |
| `msh audio configure` | Configure virtual instrument output |
| `msh interface connect` | Configure an external instrument connection |
| `msh play` | Launch live musical performance |
| `msh performance record` | Record a performance session |
| `msh doctor` | Check dependencies, devices and model availability |
| `msh status` | Show dataset and training progress |
| `msh --help` | Display the available commands |

Task commands accept configuration paths and relevant overrides, as shown in
these examples.

```powershell
msh data collect --config configs/collection.toml
msh train run --config configs/training.toml
msh play --output audio,midi
```

The first supported command is `msh data collect`. It currently accepts
individual CLI options. The configuration files and remaining commands are
planned. The existing `music-hands`, `music-hands-collect` and
`music-hands-train` entry points still support the established workflows.

## Guided dataset collection

### Capture interface

Display a live camera preview with a translucent hand-shape placeholder for
the requested anatomical hand and gesture. The placeholder can use a
reference outline and landmark positions. A side panel displays the requested
label, musical meaning, take progress and capture status.

```text
┌───────────────────────────────────────────────────────────┐
│ DATASET COLLECTION                        Progress 12/100 │
├───────────────────────────────────────┬───────────────────┤
│                                       │ Target: left hand │
│          Live camera feed             │ Pose: count_2     │
│                                       │ Meaning: D        │
│        Translucent hand-shape          │                   │
│        placeholder and landmarks      │ Take: 3/5         │
│                                       │ Frames: 18/30     │
├───────────────────────────────────────┴───────────────────┤
│ Hand detected         Recording...           Retry / Skip │
└───────────────────────────────────────────────────────────┘
```

The collector guides the user through both hands individually. It shows a
chord family for a left-hand target and a chord variation for a right-hand
target, using the shared gesture mapping.

### Capture workflow

1. Load the gesture mapping, pose templates and collection configuration.
2. Show the requested hand and shape in the preview.
3. Verify that the correct hand is detected and its landmarks are valid.
4. Capture a take when the user is ready, using the displayed target as its label.
5. Save the completed take, allow review or retry, and update progress.
6. Advance to the next target and restore progress when a session resumes.

Pressing Space starts a countdown when the requested hand is fully visible.
After capture, the performer reviews the last crop and confirms or retries
the take. The requested pose and performer confirmation establish the
training label. See the [guided image collection instructions](gesture-training-guide.md#guided-image-collection).

Vary the guide position, orientation and scale between independent takes to
capture natural variation. The guide assists data collection. Musical
recognition during performance depends on hand shape regardless of position.

### Initial collection target

| Parameter | Proposed default |
| --- | --- |
| Active poses | 9 |
| Neutral pose | 1 |
| Hands | 2 |
| Takes per pose per hand | 5 |
| Frames per take | 30 |
| Sample interval | 100 ms |
| Total target | 100 takes, 3,000 frames |

Both hands use the same ten physical pose labels. The shared classifier learns
shape identity and the runtime resolves the approved 81 chord combinations
from the left and right predictions.

### Label schema and review

The following proposed record contains one captured hand and its 21
three-dimensional landmark coordinates.

| Field | Purpose |
| --- | --- |
| `schema_version` | Dataset schema version |
| `session_id` | Collection session identifier |
| `take_id` | Independent capture take identifier |
| `frame_index` | Position of the frame within its take |
| `timestamp_ms` | Capture timestamp |
| `hand` | Anatomical left or right hand |
| `gesture` | Physical pose label such as `count_2` |
| `landmarks` | Ordered world landmark coordinates |
| `mapping_version` | Version of the mapping shown during capture |

The physical pose and hand identity are stored as the training labels. For
example, `count_2` maps to D on the left hand and Sus2 on the right hand.
Keeping the captured labels independent of musical assignments permits
remapping chords without recollecting the dataset.

The image collector saves one cropped PNG per sampled frame and a JSONL
manifest per accepted take. A take is published after all files are written.
The planned labeling task will preserve raw captures and store review
decisions separately so processed datasets can be reproduced.

### Processing and artifacts

```mermaid
flowchart LR
    A[Guided collection] --> B[Raw captures]
    B --> C[Label review]
    C --> D[Preprocessing]
    D --> E[Dataset validation]
    E --> F[Versioned training data]
    F --> G[Training pipeline]
    G --> H[Model and report]
```

Data tasks validate labels, handedness and landmark count, exclude rejected
or invalid frames, and extract versioned normalized features through the
shared core. Training and validation partitions keep complete independent
takes together. Report coverage by gesture and hand and reserve independent
collection sessions for final evaluation when sufficient data is available.

Generated data and models live in `artifacts/` inside the `code/` workspace.

```text
artifacts/
├── datasets/
│   └── <dataset-id>/
│       ├── raw/
│       ├── review/
│       └── processed/
└── runs/
    └── <run-id>/
        ├── config.toml
        ├── split_manifest.json
        ├── classifier.json
        └── report.json
```

## Training, model management and testing

Training uses a reproducible configuration specifying the processed dataset,
feature version, estimator and hyperparameters, split seed, validation
fraction, confidence threshold and output path. The initial estimator can
reuse the existing scikit-learn logistic regression implementation and
normalized landmark-distance features.

Fit preprocessing that depends on data, such as feature scaling, on the
training partition. Evaluate held-out takes and record metrics, label order,
feature version, configuration and split manifest. The model task manages
the resulting versioned classifier artifacts and selects the validated model
that the performance task loads.

| Functional test | Expected checks |
| --- | --- |
| Recognition | Handedness, pose label, confidence, stability and tracking loss |
| Mapping | All approved pose pairs, chord notes and neutral behavior |
| Audio | Note-on and note-off events, instrument output and transitions |
| Interface | Connection, musical event transmission and release behavior |
| Recognition to audio | Complete gesture-to-sound flow and latency |
| Recognition to interface | Complete gesture-to-external-event flow and latency |

## Audio and external interfaces

Audio and Interface are sibling task groups. Audio manages internal sound
generation and local playback. Interface manages communication with externally
controlled instruments and software, such as MIDI-compatible keyboards,
hardware synthesizers and DAWs. Further hardware-specific controllers or
protocols can be supported through adapters.

Both output paths share a musical event representation in the core. Chord
mapping produces the selected musical notes, and an output router dispatches
note-on and note-off events to configured destinations. Events carry the
applicable note, velocity and timing information.

```mermaid
flowchart LR
    R[Two-hand recognition] --> M[Chord mapping]
    M --> E[Musical events]
    E --> O[Output router]
    O --> A[Audio output adapter]
    O --> I[External interface adapter]
    A --> V[Virtual instrument]
    I --> H[Hardware instrument or DAW]
```

Performance can select local audio, an external interface, or both. Output
adapters manage their own connections and release active notes on chord
changes, neutral gestures, tracking loss and shutdown. A shared event and
adapter contract supports component testing and complete pipeline testing.

## Implementation order

| Phase | Deliverable |
| --- | --- |
| 1 | Organize shared core and task packages, establish the `msh` CLI and mapping configuration |
| 2 | Guided collection with hand-shape placeholders, review, validation and preprocessing |
| 3 | Configurable training, model management and recognition testing |
| 4 | Two-hand recognition, chord mapping and integrated recognition tests |
| 5 | Musical events, virtual instruments, external interfaces and output tests |
| 6 | Live performance, session recording and additional instrument support |
