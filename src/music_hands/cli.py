"""Unified `msh` command-line interface for Music Hands."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from music_hands.tasks.data import preprocess, validate


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `msh` argument parser and register task subcommands."""
    parser = argparse.ArgumentParser(
        prog="msh",
        description="Music Hands unified command-line interface.",
    )
    subparsers = parser.add_subparsers(dest="group", metavar="<group>")

    data_parser = subparsers.add_parser(
        "data",
        help="Dataset collection, validation, and preprocessing.",
    )
    data_subparsers = data_parser.add_subparsers(dest="task", metavar="<task>")

    validate_parser = data_subparsers.add_parser(
        "validate",
        help="Validate dataset schema, landmarks, images, and class balance.",
    )
    validate.configure(validate_parser)

    preprocess_parser = data_subparsers.add_parser(
        "preprocess",
        help="Extract normalized features and split takes for training.",
    )
    preprocess.configure(preprocess_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected task handler."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
