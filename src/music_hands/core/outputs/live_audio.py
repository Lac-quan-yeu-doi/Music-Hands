"""Render sustained or rhythm-patterned gesture chords in an independent audio callback."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from music_hands.core.events import ChordChanged, ChordReleased
from music_hands.core.metronome import MetronomeConfig, MetronomeSynth
from music_hands.core.outputs.audio import AudioConfig, SynthesizerAudioAdapter
from music_hands.core.rhythm import RhythmPattern, RhythmStep


@dataclass
class _Voice:
    chord: ChordChanged
    age: int = 0
    released_at: int | None = None
    gain: float = 1.0


class LiveChordSynth:
    """Render attack, sustain, and release in the output device's requested blocks."""

    def __init__(
        self,
        config: AudioConfig,
        rhythm: RhythmPattern | None = None,
        metronome: MetronomeConfig | None = None,
    ) -> None:
        self.synth = SynthesizerAudioAdapter(config)
        rate = config.sample_rate
        spec = self.synth.spec
        self._attack = max(1, round(rate * spec.attack_ms / 1000))
        self._decay = max(1, round(rate * spec.decay_ms / 1000))
        self._release = max(1, round(rate * spec.release_ms / 1000))
        self._rhythm = rhythm
        self._metronome = (
            MetronomeSynth(metronome, sample_rate=rate) if metronome is not None else None
        )
        self._sample_clock = 0
        self._requested: ChordChanged | None = None
        self._active: _Voice | None = None
        self._voices: list[_Voice] = []

    def handle_event(self, event: ChordChanged | ChordReleased) -> None:
        """Publish the latest chord without blocking the camera loop."""
        self._requested = event if isinstance(event, ChordChanged) else None

    def _render_harmonics(self, midi_notes: tuple[int, ...], time: np.ndarray) -> np.ndarray:
        """Synthesize a normalized polyphonic waveform for `midi_notes` at `time`."""
        if not midi_notes:
            return np.zeros_like(time, dtype=np.float32)
        harmonics = getattr(self.synth.spec, "harmonics", ((1, 1.0), (2, 0.45), (3, 0.2)))
        wave = np.zeros_like(time, dtype=np.float32)
        for note in midi_notes:
            freq = 440.0 * (2.0 ** ((note - 69) / 12.0))
            for harmonic, weight in harmonics:
                wave += weight * np.sin(2.0 * np.pi * freq * harmonic * time)
        norm = max(1.0, len(midi_notes) * sum(weight for _, weight in harmonics))
        return (wave / norm).astype(np.float32, copy=False)

    def _render_voices(self, frames: int) -> np.ndarray:
        """Render `frames` samples for all active and releasing voices."""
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
            wave = self._render_harmonics(voice.chord.midi_notes, time)
            mix += wave * envelope * (voice.chord.velocity / 127.0) * voice.gain
            voice.age += frames
            if release is None or voice.age < release + self._release:
                remaining.append(voice)
        self._voices = remaining
        return mix

    def render(self, frames: int) -> np.ndarray:
        """Render the next mono block, releasing old voices across transitions."""
        requested = self._requested
        if self._rhythm is None:
            if requested != (self._active.chord if self._active else None):
                if self._active is not None:
                    self._active.released_at = self._active.age
                self._active = _Voice(requested) if requested is not None else None
                if self._active is not None:
                    self._voices.append(self._active)
            mix = self._render_voices(frames)
            if self._metronome is not None:
                mix += self._metronome.render(frames)
            return np.clip(mix, -1.0, 1.0, out=mix)

        if requested is None:
            if self._active is not None:
                self._active.released_at = self._active.age
                self._active = None
        elif self._active is not None and self._active.chord != requested:
            self._active.released_at = self._active.age
            self._active = None
            self._sample_clock = 0

        mix = np.zeros(frames, dtype=np.float32)
        segments = self._rhythm.iter_block_segments(
            self._sample_clock, frames, self.synth.config.sample_rate
        )
        for offset, seg_len, _global_step, step, is_step_start in segments:
            if is_step_start and requested is not None:
                if step in (RhythmStep.ACCENT, RhythmStep.HIT):
                    if self._active is not None:
                        self._active.released_at = self._active.age
                    gain = self._rhythm.accent_gain if step == RhythmStep.ACCENT else 1.0
                    self._active = _Voice(requested, gain=gain)
                    self._voices.append(self._active)
                elif step == RhythmStep.REST and self._active is not None:
                    self._active.released_at = self._active.age
                    self._active = None
            mix[offset : offset + seg_len] = self._render_voices(seg_len)
        self._sample_clock += frames
        if self._metronome is not None:
            mix += self._metronome.render(frames)
        return np.clip(mix, -1.0, 1.0, out=mix)


@contextmanager
def open_live_audio(
    config: AudioConfig,
    rhythm: RhythmPattern | None = None,
    metronome: MetronomeConfig | None = None,
) -> Iterator[LiveChordSynth]:
    """Open a low-latency output stream and shut it down with the preview."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as error:
        raise RuntimeError(f"Could not load the live audio backend: {error}") from error

    synth = LiveChordSynth(config, rhythm=rhythm, metronome=metronome)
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
