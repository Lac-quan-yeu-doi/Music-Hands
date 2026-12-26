"""Functional test for virtual instrument audio synthesis and output routing."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from music_hands.core.events import ChordChanged, ChordReleased, chord_to_midi_notes
from music_hands.core.outputs.audio import (
    BUILTIN_INSTRUMENTS,
    AudioBackend,
    AudioConfig,
    RecordingAudioBackend,
    SoundDeviceAudioBackend,
    SynthesizerAudioAdapter,
    write_wav,
)
from music_hands.core.outputs.router import OutputRouter
from music_hands.core.workspace import resolve_workspace_path

DEFAULT_TEST_SEQUENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("C", ("C", "E", "G")),
    ("G", ("G", "B", "D")),
    ("Am", ("A", "C", "E")),
    ("F", ("F", "A", "C")),
)


@dataclass(frozen=True)
class AudioTestResult:
    """Summary of an audio synthesis test run."""

    instrument: str
    sample_rate: int
    chords_played: tuple[str, ...]
    total_samples: int
    peak_amplitude: float
    dry_run: bool
    wav_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["chords_played"] = list(self.chords_played)
        return data


def build_test_chord_events(*, channel: int = 0, velocity: int = 100) -> list[ChordChanged]:
    """Build a deterministic C-G-Am-F chord event sequence."""
    events: list[ChordChanged] = []
    for idx, (name, notes) in enumerate(DEFAULT_TEST_SEQUENCE):
        events.append(
            ChordChanged(
                chord_name=name,
                notes=notes,
                midi_notes=chord_to_midi_notes(notes),
                velocity=velocity,
                channel=channel,
                timestamp_ms=idx * 500,
            )
        )
    return events


def run_audio_test(
    config: AudioConfig | None = None,
    *,
    dry_run: bool = False,
    render_wav: Path | str | None = None,
    backend: AudioBackend | None = None,
    root: Path | None = None,
) -> AudioTestResult:
    """Run the deterministic chord sequence through `SynthesizerAudioAdapter` and `OutputRouter`."""
    cfg = config or AudioConfig()
    cfg.validate()

    resolved_wav: Path | None = None
    if render_wav is not None:
        resolved_wav = resolve_workspace_path(render_wav, root=root)

    recorder = RecordingAudioBackend(sample_rate=cfg.sample_rate)
    if backend is not None:
        active_backend: AudioBackend = backend
    elif dry_run or resolved_wav is not None:
        active_backend = recorder
    else:
        active_backend = SoundDeviceAudioBackend(device=cfg.device)

    adapter = SynthesizerAudioAdapter(config=cfg, backend=active_backend)
    events = build_test_chord_events()
    total_samples = 0
    peak_amplitude = 0.0

    with OutputRouter(audio=adapter) as router:
        for event in events:
            result = router.dispatch(event)
            samples = result.get("audio")
            if samples is not None and len(samples) > 0:
                total_samples += int(len(samples))
                peak_amplitude = max(
                    peak_amplitude, float(max(abs(samples.min()), abs(samples.max())))
                )
                if backend is not None:
                    recorder.play_pcm(samples, cfg.sample_rate)
        router.dispatch(ChordReleased(timestamp_ms=len(events) * 500))

    if resolved_wav is not None:
        write_wav(resolved_wav, recorder.concatenated(), cfg.sample_rate)

    return AudioTestResult(
        instrument=cfg.instrument,
        sample_rate=cfg.sample_rate,
        chords_played=tuple(e.chord_name for e in events),
        total_samples=total_samples,
        peak_amplitude=round(peak_amplitude, 6),
        dry_run=dry_run or resolved_wav is not None,
        wav_path=str(resolved_wav) if resolved_wav is not None else None,
    )


def run(args: argparse.Namespace) -> int:
    """Execute `msh test audio`."""
    if args.config is not None:
        config_path = resolve_workspace_path(args.config)
        cfg = AudioConfig.load(config_path)
    else:
        cfg = AudioConfig()

    if args.instrument is not None:
        cfg = AudioConfig(
            instrument=args.instrument,
            sample_rate=cfg.sample_rate,
            volume=cfg.volume,
            duration_ms=cfg.duration_ms,
            device=cfg.device,
        )

    result = run_audio_test(
        cfg,
        dry_run=args.dry_run,
        render_wav=args.render_wav,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        chords = " -> ".join(result.chords_played)
        print(
            f"Audio test passed: instrument={result.instrument} chords=[{chords}] "
            f"samples={result.total_samples} peak={result.peak_amplitude:.4f}"
        )
        if result.wav_path is not None:
            print(f"  rendered WAV: {result.wav_path}")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure `msh test audio` arguments."""
    subparser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Workspace-relative path to an audio config JSON file",
    )
    subparser.add_argument(
        "--instrument",
        choices=tuple(BUILTIN_INSTRUMENTS),
        default=None,
        help="Override virtual instrument",
    )
    subparser.add_argument(
        "--dry-run",
        action="store_true",
        help="Synthesize audio without opening physical audio hardware",
    )
    subparser.add_argument(
        "--render-wav",
        type=Path,
        default=None,
        help="Render synthesized test output to a WAV file inside the workspace",
    )
    subparser.add_argument("--json", action="store_true", help="Print output as JSON")
    subparser.set_defaults(handler=run)
