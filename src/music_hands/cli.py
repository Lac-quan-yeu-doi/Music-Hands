"""Unified `msh` command-line interface for Music Hands."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from music_hands.tasks import audio, device, interface, testing


def build_parser() -> argparse.ArgumentParser:
    """Construct the root `msh` argument parser and register task groups."""
    parser = argparse.ArgumentParser(
        prog="msh",
        description="Music Hands unified CLI for gesture recognition, audio, and MIDI control.",
    )
    subparsers = parser.add_subparsers(dest="task_group", required=True)

    device_parser = subparsers.add_parser(
        "device",
        help="Discover and configure cameras, audio devices, and MIDI ports",
    )
    device.configure(device_parser)

    audio_parser = subparsers.add_parser(
        "audio",
        help="List virtual instruments and configure local audio synthesis",
    )
    audio.configure(audio_parser)

    interface_parser = subparsers.add_parser(
        "interface",
        help="Configure external MIDI and instrument interface connections",
    )
    interface.configure(interface_parser)

    test_parser = subparsers.add_parser(
        "test",
        help="Run functional tests for audio synthesis and external interfaces",
    )
    testing.configure(test_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `msh` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    try:
        return int(handler(args))
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
