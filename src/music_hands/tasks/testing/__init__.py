"""Functional component and pipeline testing task group."""

import argparse

from music_hands.tasks.testing import audio as audio_cmd
from music_hands.tasks.testing import interface as interface_cmd
from music_hands.tasks.testing import mapping as mapping_cmd


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register `msh test` subcommands."""
    subparsers = subparser.add_subparsers(dest="test_command", required=True)
    mapping_cmd.configure(
        subparsers.add_parser("mapping", help="Verify chord resolution from pose pairs")
    )

    audio_parser = subparsers.add_parser(
        "audio",
        help="Test virtual instrument audio synthesis and output routing",
    )
    audio_cmd.configure(audio_parser)

    interface_parser = subparsers.add_parser(
        "interface",
        help="Test external MIDI / interface connection and note lifecycle",
    )
    interface_cmd.configure(interface_parser)
