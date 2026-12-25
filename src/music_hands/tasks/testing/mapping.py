"""Verify chord calculations from left/right hand pose pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from music_hands.core.chords import DEFAULT_TWO_HAND_MAPPING, load_two_hand_mapping


def run(args: argparse.Namespace) -> int:
    """Execute the `msh test mapping` command."""
    if args.all and (args.left is not None or args.right is not None):
        print(
            "Error: cannot combine --all with --left or --right.",
            file=sys.stderr,
        )
        return 2
    if not args.all and (args.left is None or args.right is None):
        print(
            "Error: specify both --left <pose> and --right <pose>, or use --all.",
            file=sys.stderr,
        )
        return 2

    if args.config is not None:
        try:
            mapping = load_two_hand_mapping(args.config)
        except ValueError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
    else:
        mapping = DEFAULT_TWO_HAND_MAPPING

    if args.all:
        combinations = mapping.all_combinations()
        expected = len(mapping.left_families) * len(mapping.right_variations)
        for left_pose, right_pose, chord in combinations:
            notes = ", ".join(chord.notes)
            print(f"{left_pose:<13} + {right_pose:<13} -> {chord.name:<8} ({notes})")
        print(f"Verified {len(combinations)}/{expected} chord combinations.")
        return 0

    try:
        chord = mapping.resolve(args.left, args.right)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if chord is None:
        print(f"{args.left} + {args.right} -> Silence (none)")
    else:
        notes = ", ".join(chord.notes)
        print(f"{args.left} + {args.right} -> {chord.name} ({notes})")
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure CLI arguments for `msh test mapping`."""
    subparser.add_argument("--left", type=str, default=None, help="Left-hand pose label.")
    subparser.add_argument("--right", type=str, default=None, help="Right-hand pose label.")
    subparser.add_argument(
        "--all",
        action="store_true",
        help="Verify and display all 81 active two-hand chord combinations.",
    )
    subparser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a custom two-hand mapping JSON or TOML file.",
    )
    subparser.set_defaults(handler=run)
