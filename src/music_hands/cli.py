"""Unified `msh` command-line interface for Music Hands."""

import argparse
import sys
from collections.abc import Sequence

from music_hands.tasks.model import manage as model_manage
from music_hands.tasks.training import compare as train_compare
from music_hands.tasks.training import evaluate as train_evaluate
from music_hands.tasks.training import pipeline as train_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `msh` argument parser and task subcommands."""
    parser = argparse.ArgumentParser(
        prog="msh",
        description="Music Hands unified CLI for training and model management.",
    )
    subparsers = parser.add_subparsers(dest="group", required=True)

    train_parser = subparsers.add_parser("train", help="Train, evaluate, and compare models")
    train_subparsers = train_parser.add_subparsers(dest="command", required=True)
    train_pipeline.configure(train_subparsers.add_parser("run", help="Execute a training run"))
    train_evaluate.configure(
        train_subparsers.add_parser("evaluate", help="Evaluate a trained model")
    )
    train_compare.configure(
        train_subparsers.add_parser("compare", help="Compare two or more training runs")
    )

    model_parser = subparsers.add_parser("model", help="List and activate trained models")
    model_manage.configure(model_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `msh`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    try:
        return int(handler(args))
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
