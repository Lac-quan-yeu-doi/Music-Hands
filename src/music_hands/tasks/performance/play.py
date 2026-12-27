"""Play virtual-instrument chords from the live single-hand preview."""

import argparse
from pathlib import Path

from music_hands import app
from music_hands.chords import DEFAULT_MAPPING, NO_CHORD, Chord, load_mapping
from music_hands.classifier import ChordClassifier
from music_hands.core.events import ChordChanged, ChordReleased, chord_to_midi_notes
from music_hands.core.metronome import MetronomeConfig
from music_hands.core.outputs.audio import AudioConfig
from music_hands.core.outputs.live_audio import open_live_audio
from music_hands.core.rhythm import MAX_BPM, MIN_BPM, resolve_rhythm
from music_hands.core.workspace import resolve_workspace_path
from music_hands.tasks.model.manage import resolve_active_model_path


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument(
        "--classifier", type=Path, help="Classifier JSON (defaults to active model)"
    )
    parser.add_argument("--mapping", type=Path, help="JSON mapping of gesture labels to chords")
    parser.add_argument("--audio-config", type=Path, help="JSON from msh audio configure")
    parser.add_argument(
        "--rhythm",
        type=str,
        default=None,
        help="Rhythm preset name, inline pattern (e.g. 'X . x -'), or JSON/TOML path",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help=f"Tempo in BPM ({MIN_BPM:g}-{MAX_BPM:g}, default: 100 or config file value)",
    )
    parser.add_argument(
        "--metronome",
        action="store_true",
        help="Enable audible metronome click track",
    )
    parser.add_argument(
        "--beats-per-bar",
        type=int,
        default=4,
        help="Beats per bar for the metronome (1-12, default: 4)",
    )
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--stable-ms", type=int, default=120)
    parser.add_argument("--mirror-input", action="store_true")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    if not 0 < args.min_confidence <= 1:
        raise ValueError("--min-confidence must be greater than 0 and at most 1")
    if args.stable_ms < 0:
        raise ValueError("--stable-ms must be nonnegative")
    if args.bpm is not None and not (MIN_BPM <= args.bpm <= MAX_BPM):
        raise ValueError(f"--bpm must be between {MIN_BPM:g} and {MAX_BPM:g}, got {args.bpm}")

    rhythm = resolve_rhythm(args.rhythm, bpm=args.bpm) if args.rhythm is not None else None
    metronome = (
        MetronomeConfig(
            bpm=args.bpm if args.bpm is not None else 100.0,
            beats_per_bar=args.beats_per_bar,
        )
        if args.metronome
        else None
    )

    camera_model = resolve_workspace_path(args.model)
    if not camera_model.is_file():
        raise ValueError(f"Hand Landmarker model not found: {camera_model}")
    classifier_path = (
        resolve_workspace_path(args.classifier) if args.classifier else resolve_active_model_path()
    )
    classifier = ChordClassifier.load(classifier_path)
    if args.mapping is None:
        if set(classifier.labels) - {NO_CHORD} - DEFAULT_MAPPING.keys():
            raise ValueError("Pass --mapping to assign chords to this model's gesture labels")
        mapping = DEFAULT_MAPPING
    else:
        mapping = load_mapping(resolve_workspace_path(args.mapping), classifier.labels)
    midi_notes = {chord: chord_to_midi_notes(chord.notes) for chord in mapping.values()}
    config = (
        AudioConfig.load(resolve_workspace_path(args.audio_config))
        if args.audio_config
        else AudioConfig()
    )
    with open_live_audio(config, rhythm=rhythm, metronome=metronome) as audio:

        def on_chord(chord: Chord | None, timestamp: int) -> None:
            if chord is None:
                audio.handle_event(ChordReleased(timestamp_ms=timestamp))
            else:
                audio.handle_event(
                    ChordChanged(chord.name, chord.notes, midi_notes[chord], timestamp_ms=timestamp)
                )

        app.run(
            camera_index=args.camera,
            model=camera_model,
            threshold=0.25,
            stable_ms=args.stable_ms,
            classifier=classifier,
            min_confidence=args.min_confidence,
            mapping=mapping,
            mirror_input=args.mirror_input,
            on_chord=on_chord,
        )
    return 0
