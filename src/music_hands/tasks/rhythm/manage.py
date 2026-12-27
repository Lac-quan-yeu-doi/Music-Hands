"""Rhythm preset and pattern manager (`msh rhythm ...`)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from music_hands.core.rhythm import (
    DEFAULT_BPM,
    DEFAULT_STEPS_PER_BEAT,
    MAX_BPM,
    MIN_BPM,
    RHYTHM_PRESETS,
    RhythmPattern,
    load_rhythm_file,
    parse_pattern_string,
)
from music_hands.core.workspace import resolve_workspace_path, to_workspace_relative

DEFAULT_RHYTHMS_DIR = Path("artifacts/rhythms")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_rhythm_name(name: str) -> str:
    """Validate that a rhythm name is a safe filename without path separators."""
    cleaned = name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("Rhythm name must not be empty or '.' / '..'")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Rhythm name must not contain path separators or '..': {name!r}")
    if not _SAFE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Rhythm name {name!r} contains invalid characters; "
            "use letters, digits, '.', '_', or '-'"
        )
    return cleaned


def _format_pattern_steps(pattern: RhythmPattern) -> str:
    return " ".join(step.value for step in pattern.steps)


def _serialize_toml(pattern: RhythmPattern) -> str:
    escaped_name = pattern.name.replace("\\", "\\\\").replace('"', '\\"')
    steps_str = _format_pattern_steps(pattern)
    return (
        f'name = "{escaped_name}"\n'
        f'pattern = "{steps_str}"\n'
        f"bpm = {pattern.bpm:g}\n"
        f"steps_per_beat = {pattern.steps_per_beat}\n"
        f"accent_gain = {pattern.accent_gain:g}\n"
    )


def _serialize_json(pattern: RhythmPattern) -> str:
    payload = {
        "name": pattern.name,
        "pattern": _format_pattern_steps(pattern),
        "bpm": pattern.bpm,
        "steps_per_beat": pattern.steps_per_beat,
        "accent_gain": pattern.accent_gain,
    }
    return json.dumps(payload, indent=2) + "\n"


def list_rhythms(
    rhythms_dir: str | Path | None = None,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Return built-in rhythm presets and saved rhythm files in the workspace."""
    target_dir = resolve_workspace_path(
        rhythms_dir if rhythms_dir is not None else DEFAULT_RHYTHMS_DIR,
        workspace_root,
    )
    presets = [
        {
            "name": name,
            "pattern": pattern_str,
            "steps_per_beat": steps_per_beat,
        }
        for name, (pattern_str, steps_per_beat) in sorted(RHYTHM_PRESETS.items())
    ]

    saved: list[dict[str, Any]] = []
    if target_dir.is_dir():
        candidates = sorted(
            path
            for path in target_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".json", ".toml"}
        )
        for path in candidates:
            rel_path = to_workspace_relative(path, workspace_root)
            try:
                loaded = load_rhythm_file(path)
                saved.append(
                    {
                        "name": loaded.name,
                        "path": rel_path,
                        "pattern": _format_pattern_steps(loaded),
                        "bpm": loaded.bpm,
                        "steps_per_beat": loaded.steps_per_beat,
                        "valid": True,
                    }
                )
            except (OSError, ValueError) as error:
                saved.append(
                    {
                        "name": path.stem,
                        "path": rel_path,
                        "valid": False,
                        "error": str(error),
                    }
                )

    return {
        "rhythms_dir": to_workspace_relative(target_dir, workspace_root),
        "presets": presets,
        "saved": saved,
    }


def create_rhythm_file(
    *,
    name: str,
    pattern: str,
    bpm: float = DEFAULT_BPM,
    subdivision: int = DEFAULT_STEPS_PER_BEAT,
    fmt: str = "json",
    output: str | Path | None = None,
    workspace_root: Path | None = None,
) -> tuple[Path, RhythmPattern]:
    """Validate parameters and write a custom rhythm file inside the workspace."""
    safe_name = validate_rhythm_name(name)
    if not (MIN_BPM <= bpm <= MAX_BPM):
        raise ValueError(f"BPM must be between {MIN_BPM:g} and {MAX_BPM:g}, got {bpm}")
    if fmt not in {"json", "toml"}:
        raise ValueError(f"Unsupported format {fmt!r}; expected 'json' or 'toml'")

    parsed = parse_pattern_string(
        pattern,
        bpm=bpm,
        steps_per_beat=subdivision,
        name=safe_name,
    )

    default_path = DEFAULT_RHYTHMS_DIR / f"{safe_name}.{fmt}"
    target_path = resolve_workspace_path(
        output if output is not None else default_path, workspace_root
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    content = _serialize_json(parsed) if fmt == "json" else _serialize_toml(parsed)
    target_path.write_text(content, encoding="utf-8")
    return target_path, parsed


def _handle_list(args: argparse.Namespace) -> int:
    summary = list_rhythms(args.rhythms_dir)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print("Built-in rhythm presets:")
    for preset in summary["presets"]:
        print(
            f"  - {preset['name']}: {preset['pattern']} (steps_per_beat={preset['steps_per_beat']})"
        )

    print(f"\nSaved rhythm files ({summary['rhythms_dir']}):")
    if not summary["saved"]:
        print("  (none)")
        return 0

    for entry in summary["saved"]:
        if entry["valid"]:
            print(
                f"  - {entry['name']} [{entry['path']}]: {entry['pattern']} "
                f"(bpm={entry['bpm']:g}, steps_per_beat={entry['steps_per_beat']})"
            )
        else:
            print(f"  - {entry['name']} [{entry['path']}]: INVALID ({entry['error']})")
    return 0


def _handle_validate(args: argparse.Namespace) -> int:
    resolved = resolve_workspace_path(args.path)
    loaded = load_rhythm_file(resolved)
    rel_path = to_workspace_relative(resolved)
    print(
        f"Valid rhythm file: {rel_path}\n"
        f"  name: {loaded.name}\n"
        f"  pattern: {_format_pattern_steps(loaded)}\n"
        f"  bpm: {loaded.bpm:g}\n"
        f"  steps_per_beat: {loaded.steps_per_beat}\n"
        f"  accent_gain: {loaded.accent_gain:g}"
    )
    return 0


def _handle_create(args: argparse.Namespace) -> int:
    target_path, parsed = create_rhythm_file(
        name=args.name,
        pattern=args.pattern,
        bpm=args.bpm,
        subdivision=args.subdivision,
        fmt=args.format,
        output=args.output,
    )
    rel_path = to_workspace_relative(target_path)
    print(
        f"Created rhythm file: {rel_path}\n"
        f"  name: {parsed.name}\n"
        f"  pattern: {_format_pattern_steps(parsed)}\n"
        f"  bpm: {parsed.bpm:g}\n"
        f"  steps_per_beat: {parsed.steps_per_beat}"
    )
    return 0


def configure(parser: argparse.ArgumentParser) -> None:
    """Register `msh rhythm` subcommands."""
    subparsers = parser.add_subparsers(dest="rhythm_command", required=True)

    list_parser = subparsers.add_parser(
        "list",
        help="List built-in rhythm presets and saved rhythm files",
    )
    list_parser.add_argument(
        "--rhythms-dir",
        type=Path,
        default=None,
        help="Directory to scan for saved .json/.toml rhythm files (default: artifacts/rhythms)",
    )
    list_parser.add_argument(
        "--json",
        action="store_true",
        help="Print output as JSON",
    )
    list_parser.set_defaults(handler=_handle_list)

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate a JSON or TOML rhythm file",
    )
    validate_parser.add_argument(
        "path",
        type=Path,
        help="Path to the rhythm .json or .toml file inside the workspace",
    )
    validate_parser.set_defaults(handler=_handle_validate)

    create_parser = subparsers.add_parser(
        "create",
        help="Create and save a custom rhythm file",
    )
    create_parser.add_argument(
        "--name",
        required=True,
        help="Safe rhythm name (used as filename stem when --output is omitted)",
    )
    create_parser.add_argument(
        "--pattern",
        required=True,
        help="Rhythm step pattern using X (accent), x (hit), - (sustain), . (rest)",
    )
    create_parser.add_argument(
        "--bpm",
        type=float,
        default=DEFAULT_BPM,
        help=f"Tempo in BPM ({MIN_BPM:g}-{MAX_BPM:g}, default: {DEFAULT_BPM:g})",
    )
    create_parser.add_argument(
        "--subdivision",
        type=int,
        default=DEFAULT_STEPS_PER_BEAT,
        help=f"Steps per beat (default: {DEFAULT_STEPS_PER_BEAT})",
    )
    create_parser.add_argument(
        "--format",
        choices=("json", "toml"),
        default="json",
        help="Output file format (default: json)",
    )
    create_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path inside the workspace (default: artifacts/rhythms/<name>.<format>)",
    )
    create_parser.set_defaults(handler=_handle_create)
