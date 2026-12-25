"""Validate a two-hand chord mapping configuration file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from music_hands.core.chords import DEFAULT_TWO_HAND_MAPPING, load_two_hand_mapping


def run(args: argparse.Namespace) -> int:
    """Execute the `msh mapping validate` command."""
    if args.path is not None and args.config is not None and args.path != args.config:
        print("Error: specify either positional path or --config, not both.", file=sys.stderr)
        return 2

    target: Path | None = args.config if args.config is not None else args.path
    if target is None:
        combos = len(DEFAULT_TWO_HAND_MAPPING.all_combinations())
        print(
            f"Valid built-in two-hand mapping: "
            f"{len(DEFAULT_TWO_HAND_MAPPING.left_families)} families, "
            f"{len(DEFAULT_TWO_HAND_MAPPING.right_variations)} variations, "
            f"{combos} combinations."
        )
        return 0

    try:
        mapping = load_two_hand_mapping(target)
    except ValueError as error:
        print(f"Invalid mapping {target}: {error}", file=sys.stderr)
        return 1

    combos = len(mapping.all_combinations())
    print(
        f"Valid mapping {target}: "
        f"{len(mapping.left_families)} families, "
        f"{len(mapping.right_variations)} variations, "
        f"{combos} combinations."
    )
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure CLI arguments for `msh mapping validate`."""
    subparser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=None,
        help="Path to a two-hand mapping JSON or TOML file to validate.",
    )
    subparser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a two-hand mapping JSON or TOML file to validate.",
    )
    subparser.set_defaults(handler=run)
