"""Standard MIDI message builders, port abstractions, and MIDI output adapter."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from music_hands.core.events import ChordChanged, ChordReleased, MusicalEvent, NoteOff, NoteOn


def _validate_midi_byte(value: int, name: str, maximum: int = 127) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"MIDI {name} must be an integer in [0, {maximum}], got {value!r}")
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
        if self.port_name is not None and not isinstance(self.port_name, str):
            raise ValueError(f"MIDI port_name must be a string or null, got {self.port_name!r}")
        _validate_midi_byte(self.channel, "channel", maximum=15)
        _validate_midi_byte(self.velocity, "velocity", maximum=127)
        if self.velocity == 0:
            raise ValueError("MIDI default velocity must be at least 1")
        if not isinstance(self.protocol, str) or self.protocol not in ("midi",):
            raise ValueError(f"Unsupported interface protocol: {self.protocol!r}")
        if not isinstance(self.dry_run, bool):
            raise ValueError(f"MIDI dry_run must be true or false, got {self.dry_run!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MidiConfig:
        """Construct and validate a MidiConfig from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError("Expected a MIDI config JSON object")
        port_name = data.get("port_name")
        if port_name is not None and not isinstance(port_name, str):
            raise ValueError(f"port_name must be a string or null, got {port_name!r}")
        channel = data.get("channel", 0)
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise ValueError(f"channel must be an integer, got {channel!r}")
        velocity = data.get("velocity", 100)
        if isinstance(velocity, bool) or not isinstance(velocity, int):
            raise ValueError(f"velocity must be an integer, got {velocity!r}")
        protocol = data.get("protocol", "midi")
        if not isinstance(protocol, str):
            raise ValueError(f"protocol must be a string, got {protocol!r}")
        dry_run = data.get("dry_run", False)
        if not isinstance(dry_run, bool):
            raise ValueError(f"dry_run must be true or false, got {dry_run!r}")
        config = cls(
            port_name=port_name,
            channel=channel,
            velocity=velocity,
            protocol=protocol,
            dry_run=dry_run,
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
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid MIDI config JSON: {path}") from error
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
        self._note_channels: dict[int, int] = {}
        self._last_channel: int | None = None

    def _send(self, message: bytes, sent: list[bytes]) -> None:
        self.port.send(message)
        sent.append(message)

    def _resolve_channel(self, event_channel: int | None) -> int:
        channel = self.config.channel if event_channel is None else event_channel
        return _validate_midi_byte(channel, "channel", maximum=15)

    def _note_channel(self, note: int, fallback: int) -> int:
        return self._note_channels.get(note, fallback)

    def _release_note(self, note: int, channel: int, sent: list[bytes]) -> None:
        self._send(note_off_message(note, velocity=0, channel=channel), sent)
        self.active_notes.discard(note)
        self._note_channels.pop(note, None)

    def handle_event(self, event: MusicalEvent) -> list[bytes]:
        """Dispatch a musical event as MIDI messages, returning all sent messages."""
        sent: list[bytes] = []
        if isinstance(event, ChordChanged):
            channel = self._resolve_channel(event.channel)
            velocity = event.velocity if event.velocity else self.config.velocity
            _validate_midi_byte(velocity, "velocity")
            for note in event.midi_notes:
                _validate_midi_byte(note, "note")
            previous_channel = self._last_channel if self._last_channel is not None else channel
            for note in sorted(self.active_notes):
                self._release_note(note, self._note_channel(note, previous_channel), sent)
            self._note_channels.clear()
            for note in event.midi_notes:
                self._send(note_on_message(note, velocity=velocity, channel=channel), sent)
                self.active_notes.add(note)
                self._note_channels[note] = channel
            self._last_channel = channel
            return sent
        if isinstance(event, ChordReleased):
            fallback = (
                self._last_channel
                if self._last_channel is not None
                else self._resolve_channel(None)
            )
            if event.channel is not None:
                fallback = self._resolve_channel(event.channel)
            to_release = (
                sorted(n for n in event.midi_notes if n in self.active_notes)
                if event.midi_notes
                else sorted(self.active_notes)
            )
            for note in to_release:
                self._release_note(note, self._note_channel(note, fallback), sent)
            return sent
        if isinstance(event, NoteOn):
            channel = self._resolve_channel(event.channel)
            message = note_on_message(event.midi_note, velocity=event.velocity, channel=channel)
            self._send(message, sent)
            self.active_notes.add(event.midi_note)
            self._note_channels[event.midi_note] = channel
            self._last_channel = channel
            return sent
        if isinstance(event, NoteOff):
            channel = self._resolve_channel(event.channel)
            self._send(
                note_off_message(event.midi_note, velocity=event.velocity, channel=channel),
                sent,
            )
            self.active_notes.discard(event.midi_note)
            self._note_channels.pop(event.midi_note, None)
            return sent
        raise TypeError(f"Unsupported musical event: {type(event).__name__}")

    def release_all(self) -> list[bytes]:
        """Release all currently active notes and send All Notes Off."""
        sent: list[bytes] = []
        fallback = self._last_channel if self._last_channel is not None else self.config.channel
        channels: set[int] = set()
        for note in sorted(self.active_notes):
            channel = self._note_channel(note, fallback)
            self._release_note(note, channel, sent)
            channels.add(channel)
        self.active_notes.clear()
        self._note_channels.clear()
        if not channels:
            channels.add(fallback)
        for channel in sorted(channels):
            self._send(all_notes_off_message(channel=channel), sent)
        self._last_channel = None
        return sent

    def close(self) -> None:
        """Release active notes and close the MIDI port."""
        try:
            self.release_all()
        finally:
            self.port.close()
