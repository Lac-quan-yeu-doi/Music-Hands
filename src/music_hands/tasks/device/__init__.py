"""Device discovery and configuration task group."""

import argparse

from music_hands.tasks.device import list as list_cmd


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register `msh device` subcommands."""
    subparsers = subparser.add_subparsers(dest="device_command", required=True)
    list_parser = subparsers.add_parser(
        "list",
        help="Discover available cameras, audio devices, and MIDI ports",
    )
    list_cmd.configure(list_parser)
