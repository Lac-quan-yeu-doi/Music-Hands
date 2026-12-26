"""List built-in virtual instruments."""

from __future__ import annotations

import argparse
import json

from music_hands.core.outputs.audio import BUILTIN_INSTRUMENTS


def run(args: argparse.Namespace) -> int:
    """Execute `msh audio instruments`."""
    if args.json:
        payload = [
            {
                "name": spec.name,
                "description": spec.description,
                "attack_ms": spec.attack_ms,
                "decay_ms": spec.decay_ms,
                "sustain_level": spec.sustain_level,
                "release_ms": spec.release_ms,
                "harmonics": len(spec.harmonics),
            }
            for spec in BUILTIN_INSTRUMENTS.values()
        ]
        print(json.dumps(payload, indent=2))
        return 0

    print("Built-in virtual instruments:")
    for spec in BUILTIN_INSTRUMENTS.values():
        print(f"  {spec.name}: {spec.description}")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure `msh audio instruments` arguments."""
    subparser.add_argument("--json", action="store_true", help="Print output as JSON")
    subparser.set_defaults(handler=run)
