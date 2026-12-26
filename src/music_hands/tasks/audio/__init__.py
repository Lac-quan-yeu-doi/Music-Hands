"""Audio synthesis and local playback configuration task group."""

import argparse

from music_hands.tasks.audio import configure as configure_cmd
from music_hands.tasks.audio import instruments as instruments_cmd


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register `msh audio` subcommands."""
    subparsers = subparser.add_subparsers(dest="audio_command", required=True)
    instruments_parser = subparsers.add_parser(
        "instruments",
        help="List built-in virtual instruments",
    )
    instruments_cmd.configure(instruments_parser)

    configure_parser = subparsers.add_parser(
        "configure",
        help="Validate and save virtual instrument audio configuration",
    )
    configure_cmd.configure(configure_parser)
