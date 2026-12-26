"""Pure-Python/NumPy virtual instrument synthesizer and audio output adapters."""

from __future__ import annotations

import json
import wave
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from music_hands.core.events import (
    ChordChanged,
    ChordReleased,
    MusicalEvent,
    NoteOff,
    NoteOn,
    midi_to_freq,
)


@dataclass(frozen=True)
class InstrumentSpec:
    """Definition of a built-in virtual instrument timbre and envelope."""

    name: str
    description: str
    harmonics: tuple[tuple[float, float], ...]
    attack_ms: float = 10.0
    decay_ms: float = 80.0
    sustain_level: float = 0.7
    release_ms: float = 100.0
    detune_cents: float = 0.0


BUILTIN_INSTRUMENTS: dict[str, InstrumentSpec] = {
    "sine": InstrumentSpec(
        name="sine",
        description="Clean sine-wave synthesizer with smooth envelope",
        harmonics=((1.0, 1.0),),
        attack_ms=10.0,
        decay_ms=50.0,
        sustain_level=0.85,
        release_ms=80.0,
    ),
    "electric_piano": InstrumentSpec(
        name="electric_piano",
        description="Warm electric piano with bell-like harmonics and decay",
        harmonics=((1.0, 1.0), (2.0, 0.35), (3.0, 0.15), (4.0, 0.05)),
        attack_ms=5.0,
        decay_ms=220.0,
        sustain_level=0.35,
        release_ms=120.0,
    ),
    "pad": InstrumentSpec(
        name="pad",
        description="Rich detuned ambient chord pad with slow attack",
        harmonics=((1.0, 1.0), (2.0, 0.45), (0.5, 0.3)),
        attack_ms=80.0,
        decay_ms=150.0,
        sustain_level=0.8,
        release_ms=200.0,
        detune_cents=6.0,
    ),
}


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _require_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _require_optional_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or null, got {value!r}")
    return value


@dataclass(frozen=True)
class AudioConfig:
    """Configuration for virtual instrument synthesis and local audio output."""

    instrument: str = "electric_piano"
    sample_rate: int = 44100
    volume: float = 0.5
    duration_ms: int = 500
    device: str | None = None

    def validate(self) -> None:
        """Validate configuration parameters, raising ValueError on invalid values."""
        if not isinstance(self.instrument, str) or self.instrument not in BUILTIN_INSTRUMENTS:
            available = ", ".join(sorted(BUILTIN_INSTRUMENTS))
            raise ValueError(f"Unknown instrument {self.instrument!r}. Available: {available}")
        sample_rate = _require_int(self.sample_rate, "sample_rate")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        volume = _require_number(self.volume, "volume")
        if not 0.0 <= volume <= 1.0:
            raise ValueError(f"volume must be in [0.0, 1.0], got {self.volume}")
        duration_ms = _require_int(self.duration_ms, "duration_ms")
        if duration_ms <= 0:
            raise ValueError(f"duration_ms must be positive, got {self.duration_ms}")
        _require_optional_str(self.device, "device")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioConfig:
        """Construct and validate an AudioConfig from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError("Expected an audio config JSON object")
        config = cls(
            instrument=data.get("instrument", "electric_piano"),
            sample_rate=_require_int(data.get("sample_rate", 44100), "sample_rate"),
            volume=_require_number(data.get("volume", 0.5), "volume"),
            duration_ms=_require_int(data.get("duration_ms", 500), "duration_ms"),
            device=_require_optional_str(data.get("device"), "device"),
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
    def load(cls, path: Path) -> AudioConfig:
        """Load and validate an AudioConfig from a JSON file."""
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid audio config JSON: {path}") from error
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(data)


class AudioBackend(Protocol):
    """Protocol for audio playback backends."""

    def play_pcm(self, samples: np.ndarray, sample_rate: int) -> None:
        """Play or consume float32 PCM samples in [-1.0, 1.0]."""

    def close(self) -> None:
        """Release any backend resources."""


class NullAudioBackend:
    """No-op audio backend for headless dry runs and testing."""

    def play_pcm(self, samples: np.ndarray, sample_rate: int) -> None:
        return None

    def close(self) -> None:
        return None


@dataclass
class RecordingAudioBackend:
    """In-memory audio backend that records synthesized buffers for inspection or WAV export."""

    buffers: list[np.ndarray] = field(default_factory=list)
    sample_rate: int = 44100
    closed: bool = False

    def play_pcm(self, samples: np.ndarray, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.buffers.append(np.asarray(samples, dtype=np.float32).copy())

    def concatenated(self) -> np.ndarray:
        """Return all recorded buffers concatenated into a single float32 array."""
        if not self.buffers:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.buffers)

    def close(self) -> None:
        self.closed = True


class SoundDeviceAudioBackend:
    """Optional `sounddevice` playback backend when the package is installed."""

    def __init__(self, device: str | int | None = None) -> None:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "sounddevice is not installed; use --dry-run or --render-wav"
            ) from error
        self._sd = sd
        self._device = device

    def play_pcm(self, samples: np.ndarray, sample_rate: int) -> None:
        self._sd.play(samples, samplerate=sample_rate, device=self._device, blocking=True)

    def close(self) -> None:
        self._sd.stop()


def write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write mono float32 PCM samples in [-1.0, 1.0] to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return path


def _adsr_envelope(num_samples: int, sample_rate: int, spec: InstrumentSpec) -> np.ndarray:
    """Generate a normalized ADSR envelope array of length `num_samples`."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    attack = min(int(round(spec.attack_ms * sample_rate / 1000.0)), num_samples)
    release = min(int(round(spec.release_ms * sample_rate / 1000.0)), num_samples - attack)
    decay = min(
        int(round(spec.decay_ms * sample_rate / 1000.0)),
        max(0, num_samples - attack - release),
    )
    sustain = max(0, num_samples - attack - decay - release)

    parts: list[np.ndarray] = []
    if attack > 0:
        parts.append(np.linspace(0.0, 1.0, attack, endpoint=False, dtype=np.float32))
    if decay > 0:
        parts.append(np.linspace(1.0, spec.sustain_level, decay, endpoint=False, dtype=np.float32))
    if sustain > 0:
        parts.append(np.full(sustain, spec.sustain_level, dtype=np.float32))
    if release > 0:
        start_level = spec.sustain_level if (sustain > 0 or decay > 0) else 1.0
        parts.append(np.linspace(start_level, 0.0, release, endpoint=True, dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(num_samples, dtype=np.float32)


class SynthesizerAudioAdapter:
    """Synthesize musical events into PCM audio and dispatch to an AudioBackend."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        backend: AudioBackend | None = None,
    ) -> None:
        self.config = config or AudioConfig()
        self.config.validate()
        self.backend: AudioBackend = backend or NullAudioBackend()
        self.spec = BUILTIN_INSTRUMENTS[self.config.instrument]
        self.active_notes: set[int] = set()

    def synthesize_notes(
        self,
        midi_notes: Sequence[int],
        duration_ms: int | None = None,
        velocity: int = 100,
    ) -> np.ndarray:
        """Synthesize a polyphonic buffer for `midi_notes` using the configured instrument."""
        dur_ms = self.config.duration_ms if duration_ms is None else duration_ms
        num_samples = max(1, int(round(dur_ms * self.config.sample_rate / 1000.0)))
        if not midi_notes or velocity <= 0:
            return np.zeros(num_samples, dtype=np.float32)

        t = np.arange(num_samples, dtype=np.float32) / float(self.config.sample_rate)
        envelope = _adsr_envelope(num_samples, self.config.sample_rate, self.spec)
        vel_scale = max(0.0, min(1.0, velocity / 127.0))
        pcm = self.render_harmonics(midi_notes, t) * envelope * vel_scale
        return np.clip(pcm, -1.0, 1.0).astype(np.float32)

    def render_harmonics(self, midi_notes: Sequence[int], t: np.ndarray) -> np.ndarray:
        """Render instrument waveforms at the given times in seconds."""
        mix = np.zeros(len(t), dtype=np.float32)
        detune_ratios = (
            (
                1.0,
                2.0 ** (self.spec.detune_cents / 1200.0),
                2.0 ** (-self.spec.detune_cents / 1200.0),
            )
            if self.spec.detune_cents > 0.0
            else (1.0,)
        )

        for note in midi_notes:
            base_freq = midi_to_freq(note)
            for detune_ratio in detune_ratios:
                for harmonic_mult, harmonic_amp in self.spec.harmonics:
                    freq = base_freq * harmonic_mult * detune_ratio
                    if freq >= self.config.sample_rate * 0.45:
                        continue
                    mix += (harmonic_amp / len(detune_ratios)) * np.sin(2.0 * np.pi * freq * t)

        norm_factor = max(1.0, float(len(midi_notes)) * sum(amp for _, amp in self.spec.harmonics))
        return mix * (self.config.volume / norm_factor)

    def handle_event(self, event: MusicalEvent) -> np.ndarray | None:
        """Process a musical event, synthesize audio if applicable, and send to backend."""
        if isinstance(event, ChordChanged):
            self.active_notes = set(event.midi_notes)
            samples = self.synthesize_notes(event.midi_notes, velocity=event.velocity)
            self.backend.play_pcm(samples, self.config.sample_rate)
            return samples
        if isinstance(event, ChordReleased):
            if event.midi_notes:
                self.active_notes.difference_update(event.midi_notes)
            else:
                self.active_notes.clear()
            return None
        if isinstance(event, NoteOn):
            self.active_notes.add(event.midi_note)
            samples = self.synthesize_notes((event.midi_note,), velocity=event.velocity)
            self.backend.play_pcm(samples, self.config.sample_rate)
            return samples
        if isinstance(event, NoteOff):
            self.active_notes.discard(event.midi_note)
            return None
        raise TypeError(f"Unsupported musical event: {type(event).__name__}")

    def release_all(self) -> None:
        """Clear all active notes."""
        self.active_notes.clear()

    def close(self) -> None:
        """Release active notes and close the underlying backend."""
        self.release_all()
        self.backend.close()
