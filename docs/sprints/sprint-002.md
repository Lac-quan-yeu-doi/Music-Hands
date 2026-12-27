# Sprint 002: Two-Hand Live Performance & Rhythm

- **Status:** Completed (on `development` / `release/0.1.0`)
- **Release Target:** `release/0.1.0`
- **Dates:** 2026-12-26 – 2026-12-27

## Goal

Deliver live two-hand chord playback, per-hand recognition status, custom chord
rhythm patterns, a configurable metronome, a synchronized beat/bar indicator,
and a rhythm preset/pattern manager.

## Planned Features

- [x] **Live two-hand chord playback.** Use `TwoHandMapping` in live playback:
  the left-hand pose selects the root and the right-hand pose selects the
  variation. Release the chord when either hand goes neutral or leaves the frame.
- [x] **Per-hand recognition display.** Show each hand's recognized pose and
  whether it is stable in the camera preview.
- [x] **Custom chord rhythm patterns.** Create or select a rhythm pattern
  (hits, accents, sustains, rests across a bar at a chosen BPM) so `msh play`
  re-triggers and shapes the active chord to that rhythm.
- [x] **Configurable metronome.** Set BPM and beats-per-bar to hear an accented
  first beat in each bar mixed alongside live chords in `msh play`.
- [x] **Beat and bar indicator.** Show the current beat and bar in the camera
  preview, synchronized with the tempo.
- [x] **Rhythm Preset & Pattern Manager (`msh rhythm ...`).** List, validate,
  and create custom JSON/TOML rhythm files inside `artifacts/rhythms/`.
- [ ] **One built-in 4/4 drum groove.** Deferred to a future sprint.

## Delivered Features & PRs

| Feature / Fix | Branch / PR | Summary |
| --- | --- | --- |
| Custom chord rhythm patterns | `feat/chord-rhythm` (PR #18 / #22) | Added `core/rhythm.py`, `LiveChordSynth` rhythm scheduling, and `msh play --rhythm` / `--bpm`. |
| Live two-hand chord playback | `feat/two-hand-live-playback` (PR #19 / #24) | Added `TwoHandFrame`, `open_two_hand_camera`, `TwoHandRecognizer`, and `music-hands --two-hand`. |
| Per-hand recognition display | `feat/per-hand-recognition-display` (PR #21 / #23) | Added `HandDisplayStatus`, `format_per_hand_lines`, and HUD integration in `app.py`. |
| Configurable metronome | `feat/metronome` (PR #25 / #30) | Added `MetronomeConfig`, `MetronomeSynth`, `LiveChordSynth` mixing, and `msh play --metronome` / `--beats-per-bar`. |
| Beat and bar indicator | `feat/beat-bar-indicator` (PR #26 / #28) | Added `BeatBarStatus`, `BeatBarTracker`, `format_beat_bar_line`, and `beat_status_provider` HUD support. |
| Rhythm Preset & Pattern Manager | `feat/rhythm-manager` (PR #27 / #29) | Added `msh rhythm list`, `msh rhythm validate`, and `msh rhythm create` with workspace containment. |

## QA & Hardening Fixes

- **PR #20 (`fix/dev-two-hand-pinch-pose`):** Mapped geometry pinch gestures (`Gesture.INDEX`..`PINKY`) to pose labels (`pinch_index`..`pinch_pinky`) in `TwoHandRecognizer` so pinch-fallback mode resolves cleanly through `TwoHandMapping`.

## Verification

- `uv run --no-sync ruff check .` — passed
- `uv run --no-sync ruff format --check .` — passed (76 files already formatted)
- `uv run --no-sync pymarkdown --config .pymarkdown.json scan AGENTS.md README.md CONTRIBUTING.md docs` — passed
- `uv run --no-sync pytest -q` — 139 passed

## Carry-Over / Next Sprint

Brainstormed candidates for Sprint 003:

- **Unify `--two-hand` & Per-Hand HUD into `msh play`**: Wire `TwoHandRecognizer`, `BeatBarTracker`, and per-hand HUD directly into `msh play` so two-hand playback, rhythm patterns, metronome, and beat/bar display all run together in one command.
- **Live MIDI Output in `msh play` (`--output audio|midi|both`)**: Connect `msh play` to `core/outputs/midi.py` and `OutputRouter` to drive external hardware synths or DAWs.
- **Session Recording (`msh play --record`)**: Record played chord events, timestamps, and/or rendered WAV audio to `artifacts/sessions/`.
- **Chord Progression Practice Guide**: Load a target 4-bar progression (e.g. `C -> G -> Am -> F`) and highlight the current and upcoming chord in the camera preview, advancing with the beat/bar indicator.
- **Built-in 4/4 Drum Groove**: Add a synthesized kick, snare, and hi-hat backing groove at the selected BPM.
