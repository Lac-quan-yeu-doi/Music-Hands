"""Standard MIDI message builders, port abstractions, and MIDI output adapter."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from music_hands.core.events import ChordChanged, ChordReleased, MusicalEvent, NoteOff, NoteOn


def _validate_midi_byte(value: int, name: str, maximum: int = 127) -> int:
    if not 0 <= value <= maximum:
        raise ValueError(f"MIDI {name} must be in [0, {maximum}], got {value}")
    return value


def note_on_message(note: int, velocity: int = 100, channel: int = 0) -> bytes:
    """Build a 3-byte MIDI Note On message."""
    _validate_midi_byte(note, "note")
    _validate_midi_byte(velocity, "velocity")
    _validate_midi_byte(channel, "channel", maximum=15)
    return bytes((0x90 | channel, note, velocity))


def note_off_message(note: int, velocity: int = 0, channel: int = 0) -> bytes:
    """Build a 3-byte MIDI Note Off message."""
    _validate_midi_byte(note, "note")
    _validate_midi_byte(velocity, "velocity")
    _validate_midi_byte(channel, "channel", maximum=15)
    return bytes((0x80 | channel, note, velocity))


def all_notes_off_message(channel: int = 0) -> bytes:
    """Build a 3-byte MIDI All Notes Off (CC 123) message."""
    _validate_midi_byte(channel, "channel", maximum=15)
    return bytes((0xB0 | channel, 123, 0))


class MidiPort(Protocol):
    """Protocol for pluggable MIDI output ports."""

    name: str

    def send(self, message: bytes) -> None:
        """Send raw MIDI bytes to the port."""

    def close(self) -> None:
        """Close the MIDI port."""


@dataclass
class LoopbackMidiPort:
    """In-memory mockable MIDI port for dry runs, loopback tests, and diagnostics."""

    name: str = "loopback"
    sent_messages: list[bytes] = field(default_factory=list)
    is_open: bool = True

    def send(self, message: bytes) -> None:
        if not self.is_open:
            raise RuntimeError(f"MIDI port {self.name!r} is closed")
        self.sent_messages.append(bytes(message))

    def close(self) -> None:
        self.is_open = False


class MidoMidiPort:
    """Optional `mido` MIDI output port wrapper when `mido` is installed."""

    def __init__(self, port_name: str | None = None) -> None:
        try:
            import mido  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "mido is not installed; use --dry-run or --loopback for software MIDI testing"
            ) from error
        self._mido = mido
        self._port = mido.open_output(port_name)
        self.name = str(getattr(self._port, "name", port_name or "default"))

    def send(self, message: bytes) -> None:
        msg = self._mido.Message.from_bytes(message)
        self._port.send(msg)

    def close(self) -> None:
        self._port.close()


@dataclass(frozen=True)
class MidiConfig:
    """Configuration for external MIDI / instrument interface connections."""

    port_name: str | None = None
    channel: int = 0
    velocity: int = 100
    protocol: str = "midi"
    dry_run: bool = False

    def validate(self) -> None:
        """Validate MIDI configuration parameters."""
        _validate_midi_byte(self.channel, "channel", maximum=15)
        _validate_midi_byte(self.velocity, "velocity", maximum=127)
        if self.velocity == 0:
            raise ValueError("MIDI default velocity must be at least 1")
        if self.protocol not in ("midi",):
            raise ValueError(f"Unsupported interface protocol: {self.protocol!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MidiConfig:
        """Construct and validate a MidiConfig from a dictionary."""
        config = cls(
            port_name=data.get("port_name"),
            channel=int(data.get("channel", 0)),
            velocity=int(data.get("velocity", 100)),
            protocol=str(data.get("protocol", "midi")),
            dry_run=bool(data.get("dry_run", False)),
        )
        config.validate()
        return config

    def save(self, path: Path) -> Path:
        """Validate and write configuration as JSON to `path`."""
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> MidiConfig:
        """Load and validate a MidiConfig from a JSON file."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(data)


class MidiOutputAdapter:
    """Translate musical events into MIDI note-on/note-off messages and send to a MidiPort."""

    def __init__(
        self,
        port: MidiPort | None = None,
        config: MidiConfig | None = None,
    ) -> None:
        self.config = config or MidiConfig()
        self.config.validate()
        self.port: MidiPort = port or LoopbackMidiPort(name=self.config.port_name or "loopback")
        self.active_notes: set[int] = set()

    def _send(self, message: bytes, sent: list[bytes]) -> None:
        self.port.send(message)
        sent.append(message)

    def handle_event(self, event: MusicalEvent) -> list[bytes]:
        """Dispatch a musical event as MIDI messages, returning all sent messages."""
        sent: list[bytes] = []
        if isinstance(event, ChordChanged):
            channel = event.channel if event.channel is not None else self.config.channel
            velocity = event.velocity if event.velocity else self.config.velocity
            for note in sorted(self.active_notes):
                self._send(note_off_message(note, channel=channel), sent)
            self.active_notes.clear()
            for note in event.midi_notes:
                self._send(note_on_message(note, velocity=velocity, channel=channel), sent)
                self.active_notes.add(note)
            return sent
        if isinstance(event, ChordReleased):
            channel = event.channel if event.channel is not None else self.config.channel
            to_release = (
                sorted(n for n in event.midi_notes if n in self.active_notes)
                if event.midi_notes
                else sorted(self.active_notes)
            )
            for note in to_release:
                self._send(note_off_message(note, channel=channel), sent)
                self.active_notes.discard(note)
            return sent
        if isinstance(event, NoteOn):
            self._send(
                note_on_message(event.midi_note, velocity=event.velocity, channel=event.channel),
                sent,
            )
            self.active_notes.add(event.midi_note)
            return sent
        if isinstance(event, NoteOff):
            self._send(
                note_off_message(event.midi_note, velocity=event.velocity, channel=event.channel),
                sent,
            )
            self.active_notes.discard(event.midi_note)
            return sent
        raise TypeError(f"Unsupported musical event: {type(event).__name__}")

    def release_all(self) -> list[bytes]:
        """Release all currently active notes and send All Notes Off."""
        sent: list[bytes] = []
        for note in sorted(self.active_notes):
            self._send(note_off_message(note, channel=self.config.channel), sent)
        self.active_notes.clear()
        self._send(all_notes_off_message(channel=self.config.channel), sent)
        return sent

    def close(self) -> None:
        """Release active notes and close the MIDI port."""
        try:
            self.release_all()
        finally:
            self.port.close()
