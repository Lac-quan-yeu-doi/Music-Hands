"""Music Hands command-line entry point."""

import argparse
from collections.abc import Sequence

from music_hands.tasks.data import collect, inspect


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="msh", description=__doc__)
    groups = parser.add_subparsers(dest="group", required=True)
    data = groups.add_parser("data", help="Collect and prepare gesture data")
    commands = data.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect", help="Capture labeled hand images and landmarks")
    collect.configure(capture)
    viewer = commands.add_parser("inspect", help="Browse and summarize recorded dataset images")
    inspect.configure(viewer)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
