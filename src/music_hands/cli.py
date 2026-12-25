"""Unified command-line interface (`msh`) for Music Hands."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from music_hands.tasks.mapping import show as mapping_show
from music_hands.tasks.mapping import validate as mapping_validate
from music_hands.tasks.testing import mapping as test_mapping


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `msh` argument parser."""
    parser = argparse.ArgumentParser(
        prog="msh",
        description="Music Hands unified musical gesture instrument CLI.",
    )
    group_parsers = parser.add_subparsers(dest="group", required=True)

    mapping_parser = group_parsers.add_parser(
        "mapping",
        help="Manage and validate gesture-to-chord mappings.",
    )
    mapping_sub = mapping_parser.add_subparsers(dest="mapping_command", required=True)
    mapping_show.configure(
        mapping_sub.add_parser("show", help="Display the active two-hand chord mapping.")
    )
    mapping_validate.configure(
        mapping_sub.add_parser("validate", help="Validate a two-hand mapping configuration file.")
    )

    test_parser = group_parsers.add_parser(
        "test",
        help="Run functional checks on components and mappings.",
    )
    test_sub = test_parser.add_subparsers(dest="test_command", required=True)
    test_mapping.configure(
        test_sub.add_parser("mapping", help="Verify chord resolution from pose pairs.")
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `msh` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
