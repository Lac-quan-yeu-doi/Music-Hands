"""Display the active two-hand chord mapping table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from music_hands.core.chords import (
    DEFAULT_TWO_HAND_MAPPING,
    NO_CHORD,
    TwoHandMapping,
    load_two_hand_mapping,
)


def format_mapping_table(mapping: TwoHandMapping, source_label: str) -> str:
    """Format left-hand families and right-hand variations into a readable table."""
    lines = [
        f"Two-Hand Chord Mapping ({source_label}, version {mapping.version})",
        "",
        "Left-hand families:",
        f"  {'Pose':<14} {'Root':<6}",
        f"  {'-' * 14} {'-' * 6}",
    ]
    for pose, root in mapping.left_families.items():
        lines.append(f"  {pose:<14} {root:<6}")
    lines.append(f"  {mapping.neutral_pose:<14} Silence")

    lines.extend(
        [
            "",
            "Right-hand variations:",
            f"  {'Pose':<14} {'Suffix':<8} {'Label':<18} {'Semitone offsets'}",
            f"  {'-' * 14} {'-' * 8} {'-' * 18} {'-' * 16}",
        ]
    )
    for pose, var in mapping.right_variations.items():
        suffix_display = var.suffix if var.suffix else "(major)"
        offsets_display = ", ".join(str(o) for o in var.offsets)
        lines.append(f"  {pose:<14} {suffix_display:<8} {var.label:<18} {offsets_display}")
    lines.append(f"  {NO_CHORD:<14} {'-':<8} {'Neutral':<18} Silence")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    """Execute the `msh mapping show` command."""
    if args.config is not None:
        try:
            mapping = load_two_hand_mapping(args.config)
        except ValueError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        source_label = str(args.config)
    else:
        mapping = DEFAULT_TWO_HAND_MAPPING
        source_label = "built-in default"

    print(format_mapping_table(mapping, source_label))
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure CLI arguments for `msh mapping show`."""
    subparser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a custom two-hand mapping JSON or TOML file.",
    )
    subparser.set_defaults(handler=run)
