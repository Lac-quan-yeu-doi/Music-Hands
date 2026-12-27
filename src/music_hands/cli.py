"""Unified `msh` command-line interface for Music Hands."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from music_hands.tasks import audio, device, interface, rhythm, testing
from music_hands.tasks.data import collect, inspect, preprocess, validate
from music_hands.tasks.mapping import show as mapping_show
from music_hands.tasks.mapping import validate as mapping_validate
from music_hands.tasks.model import manage as model_manage
from music_hands.tasks.performance import play as performance_play
from music_hands.tasks.training import compare as train_compare
from music_hands.tasks.training import evaluate as train_evaluate
from music_hands.tasks.training import pipeline as train_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `msh` argument parser and register task subcommands."""
    parser = argparse.ArgumentParser(prog="msh", description=__doc__)
    groups = parser.add_subparsers(dest="group", required=True)

    data = groups.add_parser("data", help="Collect and prepare gesture data")
    data_commands = data.add_subparsers(dest="command", required=True)

    capture = data_commands.add_parser("collect", help="Capture labeled hand images and landmarks")
    collect.configure(capture)

    viewer = data_commands.add_parser(
        "inspect", help="Browse and summarize recorded dataset images"
    )
    inspect.configure(viewer)

    validator = data_commands.add_parser(
        "validate", help="Validate dataset schema, landmarks, images, and class balance"
    )
    validate.configure(validator)

    preprocessor = data_commands.add_parser(
        "preprocess", help="Extract normalized features and split takes for training"
    )
    preprocess.configure(preprocessor)

    train_parser = groups.add_parser("train", help="Train, evaluate, and compare models")
    train_subparsers = train_parser.add_subparsers(dest="command", required=True)
    train_pipeline.configure(train_subparsers.add_parser("run", help="Execute a training run"))
    train_evaluate.configure(
        train_subparsers.add_parser("evaluate", help="Evaluate a trained model")
    )
    train_compare.configure(
        train_subparsers.add_parser("compare", help="Compare two or more training runs")
    )

    model_parser = groups.add_parser("model", help="List and activate trained models")
    model_manage.configure(model_parser)

    play_parser = groups.add_parser(
        "play",
        help="Play virtual-instrument chords from the live single-hand preview",
    )
    performance_play.configure(play_parser)

    mapping_parser = groups.add_parser(
        "mapping",
        help="Manage and validate gesture-to-chord mappings",
    )
    mapping_commands = mapping_parser.add_subparsers(dest="mapping_command", required=True)
    mapping_show.configure(
        mapping_commands.add_parser("show", help="Display the active two-hand chord mapping")
    )
    mapping_validate.configure(
        mapping_commands.add_parser(
            "validate", help="Validate a two-hand mapping configuration file"
        )
    )

    device_parser = groups.add_parser(
        "device",
        help="Discover and configure cameras, audio devices, and MIDI ports",
    )
    device.configure(device_parser)

    audio_parser = groups.add_parser(
        "audio",
        help="List virtual instruments and configure local audio synthesis",
    )
    audio.configure(audio_parser)

    interface_parser = groups.add_parser(
        "interface",
        help="Configure external MIDI and instrument interface connections",
    )
    interface.configure(interface_parser)

    test_parser = groups.add_parser(
        "test",
        help="Run functional checks on components, audio, interfaces, and mappings",
    )
    testing.configure(test_parser)

    rhythm_parser = groups.add_parser(
        "rhythm",
        help="List, validate, and create custom rhythm presets and patterns",
    )
    rhythm.configure(rhythm_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected task handler."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is not None:
        try:
            return int(handler(args))
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
    runner = getattr(args, "run", None)
    if runner is None:
        parser.print_help()
        return 2
    try:
        result = runner(args)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
