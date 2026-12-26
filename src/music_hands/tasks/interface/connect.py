"""Configure and save external MIDI / instrument interface connection settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from music_hands.core.outputs.midi import MidiConfig
from music_hands.core.workspace import resolve_workspace_path

DEFAULT_INTERFACE_CONFIG_PATH = Path("artifacts/configs/interface.json")


def save_interface_config(
    config: MidiConfig,
    output_path: Path | str = DEFAULT_INTERFACE_CONFIG_PATH,
    *,
    root: Path | None = None,
) -> Path:
    """Validate `config` and save it inside the workspace."""
    config.validate()
    resolved = resolve_workspace_path(output_path, root=root)
    return config.save(resolved)


def run(args: argparse.Namespace) -> int:
    """Execute `msh interface connect`."""
    config = MidiConfig(
        port_name=args.port,
        channel=args.channel,
        velocity=args.velocity,
        protocol=args.protocol,
        dry_run=args.dry_run,
    )
    saved_path = save_interface_config(config, args.output)
    if args.json:
        print(json.dumps({"path": str(saved_path), "config": config.to_dict()}, indent=2))
    else:
        print(f"Saved interface config to {saved_path}")
        print(
            f"  protocol={config.protocol} port={config.port_name or 'loopback'} "
            f"channel={config.channel} velocity={config.velocity} dry_run={config.dry_run}"
        )
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure `msh interface connect` arguments."""
    subparser.add_argument("--port", default=None, help="Target MIDI output port name")
    subparser.add_argument("--channel", type=int, default=0, help="MIDI channel (0-15)")
    subparser.add_argument("--velocity", type=int, default=100, help="Default velocity (1-127)")
    subparser.add_argument(
        "--protocol",
        choices=("midi",),
        default="midi",
        help="External interface protocol",
    )
    subparser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use software loopback instead of a hardware MIDI port",
    )
    subparser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INTERFACE_CONFIG_PATH,
        help="Workspace-relative output path for the interface config JSON",
    )
    subparser.add_argument("--json", action="store_true", help="Print output as JSON")
    subparser.set_defaults(handler=run)
