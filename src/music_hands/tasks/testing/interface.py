"""Functional test for external MIDI / interface routing and note lifecycle."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from music_hands.core.events import ChordReleased
from music_hands.core.outputs.midi import (
    LoopbackMidiPort,
    MidiConfig,
    MidiOutputAdapter,
    MidiPort,
    MidoMidiPort,
)
from music_hands.core.outputs.router import OutputRouter
from music_hands.core.workspace import resolve_workspace_path
from music_hands.tasks.testing.audio import build_test_chord_events


@dataclass(frozen=True)
class InterfaceTestResult:
    """Summary of an external MIDI / interface test run."""

    port_name: str
    channel: int
    chords_dispatched: tuple[str, ...]
    messages_sent: int
    note_on_count: int
    note_off_count: int
    dry_run: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["chords_dispatched"] = list(self.chords_dispatched)
        return data


def run_interface_test(
    config: MidiConfig | None = None,
    *,
    dry_run: bool = False,
    loopback: bool = False,
    port: MidiPort | None = None,
) -> InterfaceTestResult:
    """Run the deterministic chord sequence through `MidiOutputAdapter` and `OutputRouter`."""
    cfg = config or MidiConfig()
    cfg.validate()

    use_loopback = dry_run or loopback or cfg.dry_run or cfg.port_name is None
    if port is not None:
        active_port: MidiPort = port
    elif use_loopback:
        active_port = LoopbackMidiPort(name=cfg.port_name or "loopback")
    else:
        active_port = MidoMidiPort(port_name=cfg.port_name)

    adapter = MidiOutputAdapter(port=active_port, config=cfg)
    events = build_test_chord_events(channel=cfg.channel, velocity=cfg.velocity)
    sent_messages: list[bytes] = []

    with OutputRouter(midi=adapter) as router:
        for event in events:
            result = router.dispatch(event)
            sent_messages.extend(result.get("midi", ()))
        release_res = router.dispatch(
            ChordReleased(channel=cfg.channel, timestamp_ms=len(events) * 500)
        )
        sent_messages.extend(release_res.get("midi", ()))

    # Note: OutputRouter.__exit__ calls close() -> release_all() which sends All Notes Off.
    if isinstance(active_port, LoopbackMidiPort):
        all_sent = list(active_port.sent_messages)
    else:
        all_sent = sent_messages

    note_on_count = sum(1 for msg in all_sent if len(msg) >= 1 and (msg[0] & 0xF0) == 0x90)
    note_off_count = sum(1 for msg in all_sent if len(msg) >= 1 and (msg[0] & 0xF0) == 0x80)

    return InterfaceTestResult(
        port_name=active_port.name,
        channel=cfg.channel,
        chords_dispatched=tuple(e.chord_name for e in events),
        messages_sent=len(all_sent),
        note_on_count=note_on_count,
        note_off_count=note_off_count,
        dry_run=use_loopback,
    )


def run(args: argparse.Namespace) -> int:
    """Execute `msh test interface`."""
    if args.config is not None:
        config_path = resolve_workspace_path(args.config)
        cfg = MidiConfig.load(config_path)
    else:
        cfg = MidiConfig()

    if args.port is not None or args.channel is not None:
        cfg = MidiConfig(
            port_name=args.port if args.port is not None else cfg.port_name,
            channel=args.channel if args.channel is not None else cfg.channel,
            velocity=cfg.velocity,
            protocol=cfg.protocol,
            dry_run=cfg.dry_run or args.dry_run,
        )

    result = run_interface_test(
        cfg,
        dry_run=args.dry_run,
        loopback=args.loopback,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        chords = " -> ".join(result.chords_dispatched)
        print(
            f"Interface test passed: port={result.port_name} channel={result.channel} "
            f"chords=[{chords}] messages={result.messages_sent} "
            f"(note_on={result.note_on_count}, note_off={result.note_off_count})"
        )
    return 0


def configure(subparser: argparse.ArgumentParser) -> None:
    """Configure `msh test interface` arguments."""
    subparser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Workspace-relative path to an interface config JSON file",
    )
    subparser.add_argument("--port", default=None, help="Override target MIDI port name")
    subparser.add_argument("--channel", type=int, default=None, help="Override MIDI channel (0-15)")
    subparser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run using software loopback without opening hardware MIDI ports",
    )
    subparser.add_argument(
        "--loopback",
        action="store_true",
        help="Use in-memory loopback MIDI port",
    )
    subparser.add_argument("--json", action="store_true", help="Print output as JSON")
    subparser.set_defaults(handler=run)
