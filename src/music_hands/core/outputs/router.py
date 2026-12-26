"""Output router dispatching musical events to configured audio and MIDI adapters."""

from __future__ import annotations

from typing import Any

from music_hands.core.events import MusicalEvent
from music_hands.core.outputs.audio import SynthesizerAudioAdapter
from music_hands.core.outputs.midi import MidiOutputAdapter


class OutputRouter:
    """Dispatch musical events to configured audio and/or external MIDI adapters."""

    def __init__(
        self,
        *,
        audio: SynthesizerAudioAdapter | None = None,
        midi: MidiOutputAdapter | None = None,
    ) -> None:
        self.audio = audio
        self.midi = midi

    @property
    def enabled_outputs(self) -> tuple[str, ...]:
        """Return names of currently attached output adapters."""
        names: list[str] = []
        if self.audio is not None:
            names.append("audio")
        if self.midi is not None:
            names.append("midi")
        return tuple(names)

    def dispatch(self, event: MusicalEvent) -> dict[str, Any]:
        """Dispatch `event` to all configured adapters and return per-adapter results."""
        results: dict[str, Any] = {}
        if self.audio is not None:
            results["audio"] = self.audio.handle_event(event)
        if self.midi is not None:
            results["midi"] = self.midi.handle_event(event)
        return results

    def release_all(self) -> dict[str, Any]:
        """Release active notes on all configured adapters."""
        results: dict[str, Any] = {}
        if self.audio is not None:
            self.audio.release_all()
            results["audio"] = True
        if self.midi is not None:
            results["midi"] = self.midi.release_all()
        return results

    def close(self) -> None:
        """Release active notes and close all configured adapters."""
        if self.audio is not None:
            self.audio.close()
        if self.midi is not None:
            self.midi.close()

    def __enter__(self) -> OutputRouter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
