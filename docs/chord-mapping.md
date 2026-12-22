# Gesture-to-chord mapping

## Two-hand chord instrument (approved design)

Use only the two visible hand shapes to select a complete chord. The left
hand selects a chord family and the right hand selects its variation. Both
poses are evaluated together, regardless of their positions or movements
within the camera view.

### Hand assignments

The same nine recognizable poses are used on both hands. The left-hand
families follow the natural chord order C, D, E, F, G, A, B, followed by
B♭ and F♯. The right-hand variations use reusable chord formulas, so a
single pair of hand shapes selects the entire chord.

| Hand shape | Left-hand family | Right-hand variation | Semitone offsets from root |
| --- | --- | --- | --- |
| One finger | C | Minor seventh (m7) | 0, 3, 7, 10 |
| Two fingers | D | Suspended second (sus2) | 0, 2, 7 |
| Three fingers | E | Suspended fourth (sus4) | 0, 5, 7 |
| Four fingers | F | Diminished (dim) | 0, 3, 6 |
| Five fingers | G | Augmented (aug) | 0, 4, 8 |
| Thumb-index pinch | A | Major | 0, 4, 7 |
| Thumb-middle pinch | B | Minor (m) | 0, 3, 7 |
| Thumb-ring pinch | B♭ | Dominant seventh (7) | 0, 4, 7, 10 |
| Thumb-pinky pinch | F♯ | Added ninth (add9) | 0, 4, 7, 14 |
| Loose fist | Neutral | Neutral | Silence |

The nine families and nine variations provide 81 directly playable chord
combinations. The initial families cover nine chromatic base pitches. C♯/D♭,
D♯/E♭ and G♯/A♭ are candidates for a future expanded gesture vocabulary.

### Complete chord examples

| Left-hand shape | Right-hand shape | Result | Notes |
| --- | --- | --- | --- |
| One finger | Thumb-index pinch | C | C, E, G |
| Five fingers | Thumb-index pinch | G | G, B, D |
| Thumb-index pinch | Thumb-middle pinch | Am | A, C, E |
| Four fingers | Thumb-index pinch | F | F, A, C |
| Two fingers | Thumb-middle pinch | Dm | D, F, A |
| Two fingers | Thumb-ring pinch | D7 | D, F♯, A, C |
| Five fingers | Thumb-ring pinch | G7 | G, B, D, F |
| Thumb-ring pinch | One finger | B♭m7 | B♭, D♭, F, A♭ |
| Thumb-pinky pinch | Thumb-middle pinch | F♯m | F♯, A, C♯ |
| One finger | Thumb-pinky pinch | Cadd9 | C, E, G, D |

Both hand shapes must be stable before activating the chord. Holding the
pair sustains it. Changing either shape selects the next complete chord.
A loose fist, an uncertain pose or lost tracking on either hand releases
the chord. The chord selection uses only the two pose labels and requires
no spatial zones, navigation gestures or confirmation step.

### Implementation status

The two-hand mapping is the approved design for the next recognition stage.
The current implementation recognizes individual hand poses and displays
three-note chords using a direct mapping JSON. Simultaneous two-hand
recognition, reusable chord formulas with variable-length note lists and
audio playback still require implementation.

## Physical gesture vocabulary

Collect these ten labels for a shared hand-shape classifier. The same
physical vocabulary can be used on both hands.

| Gesture label | Hand shape |
| --- | --- |
| `count_1` | Extend the index finger only |
| `count_2` | Extend the index and middle fingers (V sign) |
| `count_3` | Extend the index, middle and ring fingers |
| `count_4` | Extend the four fingers with the thumb folded in |
| `count_5` | Extend all five digits (open palm) |
| `pinch_index` | Touch the thumb tip to the index fingertip |
| `pinch_middle` | Touch the thumb tip to the middle fingertip |
| `pinch_ring` | Touch the thumb tip to the ring fingertip |
| `pinch_pinky` | Touch the thumb tip to the pinky fingertip |
| `none` | Relax the fingers into a loose fist |

Fold unused fingers toward the palm for the count poses. For pinches, keep
the other fingertips separated. The open palm is a deliberate `count_5` pose.
Include the loose fist and other unassigned, ambiguous hand shapes among
the neutral examples.

## First collection session

The [guided collection design](project-architecture.md#guided-dataset-collection)
defines the planned hand-shape placeholder interface and dataset workflow. The
following commands use the existing manual collector and trainer.

Collect the nine physical gestures and the neutral pose. The current
collector accepts one visible hand at a time. Record examples from each hand
individually, using the same pose labels and a dedicated dataset.

```powershell
.\.venv\Scripts\music-hands-collect.exe --dataset ../artifacts/chord_poses.jsonl --gestures count_1 count_2 count_3 count_4 count_5 pinch_index pinch_middle pinch_ring pinch_pinky
```

Press keys 1 through 9 to select the corresponding physical pose, or 0 for
neutral. Record at least two independent takes per label, preferably ten or
more divided between the two hands. Vary hand position, angle and distance
from the camera across takes.

Train the classifier using the same gesture names.

```powershell
.\.venv\Scripts\music-hands-train.exe --dataset ../artifacts/chord_poses.jsonl --output ../artifacts/chord_poses_classifier.json --report ../artifacts/chord_poses_report.json --gestures count_1 count_2 count_3 count_4 count_5 pinch_index pinch_middle pinch_ring pinch_pinky
```

The same training samples can be reused if the musical assignments change.
Validate the nine active poses individually and inspect the confusion matrix
before testing two-hand combinations.

See the [training guide](gesture-training-guide.md#collect-your-own-gestures)
for the capture protocol and evaluation process.

## Starter chord bank

The current single-hand learned recognition mode supports the following
[starter bank JSON](chord-bank-c-major.json). This bank is useful for testing
the physical gestures with the existing application.

| Hand shape | Full chord | Musical notes |
| --- | --- | --- |
| Thumb-index pinch | C major (C) | C, E, G |
| Thumb-middle pinch | G major (G) | G, B, D |
| Thumb-ring pinch | A minor (Am) | A, C, E |
| Thumb-pinky pinch | F major (F) | F, A, C |
| One finger | D minor (Dm) | D, F, A |
| Two fingers | E minor (Em) | E, G, B |
| Three fingers | B diminished (Bdim) | B, D, F |
| Four fingers | D major (D) | D, F♯, A |
| Five fingers | E major (E) | E, G♯, B |
| Loose fist | No chord | None |

Evaluate the direct chord mapping with the trained classifier.

```powershell
.\.venv\Scripts\music-hands.exe --classifier ../artifacts/chord_poses_classifier.json --mapping docs/chord-bank-c-major.json
```

## Current four-chord implementation

The geometry recognizer supports four direct pinch assignments without a
trained classifier.

| Gesture | Chord | Notes | Scale degree in C major |
| --- | --- | --- | --- |
| Thumb-index pinch | C | C, E, G | I |
| Thumb-middle pinch | G | G, B, D | V |
| Thumb-ring pinch | Am | A, C, E | vi |
| Thumb-pinky pinch | F | F, A, C | IV |
| Neutral or unclear pose | None | No chord | |

## Future development

First validate the physical pose vocabulary with webcam samples. Then
implement simultaneous hand tracking with independent pose classification,
generate chord notes from the approved pair mapping and connect the output
to audio playback. Further chord types, voicings, sustain, expression and
other performance features can be considered after this core interaction
has been validated.
