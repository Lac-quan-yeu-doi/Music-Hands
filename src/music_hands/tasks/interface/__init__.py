"""External MIDI and instrument interface task group."""

import argparse

from music_hands.tasks.interface import connect as connect_cmd


def configure(subparser: argparse.ArgumentParser) -> None:
    """Register `msh interface` subcommands."""
    subparsers = subparser.add_subparsers(dest="interface_command", required=True)
    connect_parser = subparsers.add_parser(
        "connect",
        help="Configure and save external MIDI/interface connection settings",
    )
    connect_cmd.configure(connect_parser)
