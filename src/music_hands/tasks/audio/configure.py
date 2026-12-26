"""Configure and validate virtual instrument and local audio output settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from music_hands.core.outputs.audio import BUILTIN_INSTRUMENTS, AudioConfig
from music_hands.core.workspace import resolve_workspace_path

DEFAULT_AUDIO_CONFIG_PATH = Path("artifacts/configs/audio.json")


def save_audio_config(
    config: AudioConfig,
    output_path: Path | str = DEFAULT_AUDIO_CONFIG_PATH,
    *,
    root: Path | None = None,
) -> Path:
    """Validate `config` and save it inside the workspace."""
    config.validate()
    resolved = resolve_workspace_path(output_path, root=root)
    return config.save(resolved)


def run(args: argparse.Namespace) -> int:
    """Execute `msh audio configure`."""
    config = AudioConfig(
        instrument=args.instrument,
        sample_rate=args.sample_rate,
        volume=args.volume,
        duration_ms=args.duration_ms,
        device=args.device,
    )
    saved_path = save_audio_config(config, args.output)
    if args.json:
        print(json.dumps({"path": str(saved_path), "config": config.to_dict()}, indent=2))
    else:
        print(f"Saved audio config to {saved_path}")
        print(
            f"  instrument={config.instrument} sample_rate={config.sample_rate} "
            f"volume={config.volume} duration_ms={config.duration_ms}"
        )
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure `msh audio configure` arguments."""
    subparser.add_argument(
        "--instrument",
        choices=tuple(BUILTIN_INSTRUMENTS),
        default="electric_piano",
        help="Built-in virtual instrument",
    )
    subparser.add_argument("--sample-rate", type=int, default=44100, help="Sample rate in Hz")
    subparser.add_argument("--volume", type=float, default=0.5, help="Output volume in [0.0, 1.0]")
    subparser.add_argument(
        "--duration-ms",
        type=int,
        default=500,
        help="Default note/chord duration in milliseconds",
    )
    subparser.add_argument("--device", default=None, help="Optional audio output device name/id")
    subparser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_AUDIO_CONFIG_PATH,
        help="Workspace-relative output path for the audio config JSON",
    )
    subparser.add_argument("--json", action="store_true", help="Print output as JSON")
    subparser.set_defaults(handler=run)
