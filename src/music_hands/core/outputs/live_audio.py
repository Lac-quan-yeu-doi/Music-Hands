"""Render sustained gesture chords in an independent audio callback."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from music_hands.core.events import ChordChanged, ChordReleased
from music_hands.core.outputs.audio import AudioConfig, SynthesizerAudioAdapter


@dataclass
class _Voice:
    chord: ChordChanged
    age: int = 0
    released_at: int | None = None


class LiveChordSynth:
    """Render attack, sustain and release in the output device's requested blocks."""

    def __init__(self, config: AudioConfig) -> None:
        self.synth = SynthesizerAudioAdapter(config)
        rate = config.sample_rate
        spec = self.synth.spec
        self._attack = max(1, round(rate * spec.attack_ms / 1000))
        self._decay = max(1, round(rate * spec.decay_ms / 1000))
        self._release = max(1, round(rate * spec.release_ms / 1000))
        self._requested: ChordChanged | None = None
        self._active: _Voice | None = None
        self._voices: list[_Voice] = []

    def handle_event(self, event: ChordChanged | ChordReleased) -> None:
        """Publish the latest chord without blocking the camera loop."""
        self._requested = event if isinstance(event, ChordChanged) else None

    def render(self, frames: int) -> np.ndarray:
        """Render the next mono block, releasing old voices across transitions."""
        requested = self._requested
        if requested != (self._active.chord if self._active else None):
            if self._active is not None:
                self._active.released_at = self._active.age
            self._active = _Voice(requested) if requested is not None else None
            if self._active is not None:
                self._voices.append(self._active)

        mix = np.zeros(frames, dtype=np.float32)
        remaining = []
        for voice in self._voices:
            ages = np.arange(voice.age, voice.age + frames)
            release = voice.released_at
            envelope_ages = ages if release is None else np.minimum(ages, release)
            attack = np.minimum(envelope_ages / self._attack, 1.0)
            decay = np.clip((envelope_ages - self._attack) / self._decay, 0.0, 1.0)
            envelope = attack * (1.0 - decay * (1.0 - self.synth.spec.sustain_level))
            if release is not None:
                envelope *= np.maximum(1.0 - (ages - release) / self._release, 0.0)
            time = ages / self.synth.config.sample_rate
            wave = self.synth.render_harmonics(voice.chord.midi_notes, time)
            mix += wave * envelope * (voice.chord.velocity / 127.0)
            voice.age += frames
            if release is None or voice.age < release + self._release:
                remaining.append(voice)
        self._voices = remaining
        return np.clip(mix, -1.0, 1.0, out=mix)


@contextmanager
def open_live_audio(config: AudioConfig) -> Iterator[LiveChordSynth]:
    """Open a low-latency output stream and shut it down with the preview."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as error:
        raise RuntimeError(f"Could not load the live audio backend: {error}") from error

    synth = LiveChordSynth(config)
    device = config.device
    if device is not None and device.isdecimal():
        device = int(device)

    def callback(output: np.ndarray, frames: int, _timing: object, _status: object) -> None:
        output[:, 0] = synth.render(frames)

    try:
        with sd.OutputStream(
            samplerate=config.sample_rate,
            device=device,
            channels=1,
            dtype="float32",
            latency="low",
            callback=callback,
        ):
            yield synth
    except sd.PortAudioError as error:
        raise RuntimeError(f"Live audio output failed: {error}") from error
