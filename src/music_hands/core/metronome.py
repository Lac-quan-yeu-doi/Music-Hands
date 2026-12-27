"""Sample-accurate metronome synthesizer for live performance."""

from dataclasses import dataclass

import numpy as np

MIN_BPM = 40.0
MAX_BPM = 240.0
MIN_BEATS_PER_BAR = 1
MAX_BEATS_PER_BAR = 12


@dataclass(frozen=True)
class MetronomeConfig:
    """Configuration for the live metronome click track."""

    bpm: float = 100.0
    beats_per_bar: int = 4
    volume: float = 0.5

    def __post_init__(self) -> None:
        if not (MIN_BPM <= self.bpm <= MAX_BPM):
            raise ValueError(f"bpm must be between {MIN_BPM:g} and {MAX_BPM:g}, got {self.bpm}")
        if not (MIN_BEATS_PER_BAR <= self.beats_per_bar <= MAX_BEATS_PER_BAR):
            raise ValueError(
                f"beats_per_bar must be between {MIN_BEATS_PER_BAR} and {MAX_BEATS_PER_BAR}, "
                f"got {self.beats_per_bar}"
            )
        if not (0.0 <= self.volume <= 1.0):
            raise ValueError(f"volume must be between 0.0 and 1.0, got {self.volume}")


def _build_click(
    sample_rate: int, freq_hz: float, amplitude: float, duration_ms: float = 25.0
) -> np.ndarray:
    """Synthesize a short percussive sine click with exponential decay."""
    length = max(1, round(sample_rate * duration_ms / 1000.0))
    t = np.arange(length, dtype=np.float32) / sample_rate
    envelope = np.exp(-6.0 * np.arange(length, dtype=np.float32) / length)
    wave = amplitude * envelope * np.sin(2.0 * np.pi * freq_hz * t)
    return wave.astype(np.float32, copy=False)


class MetronomeSynth:
    """Render a sample-accurate mono float32 metronome click track."""

    def __init__(self, config: MetronomeConfig, sample_rate: int = 44100) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.config = config
        self.sample_rate = sample_rate
        self._samples_per_beat = sample_rate * 60.0 / config.bpm
        self._sample_pos = 0
        self._accent_click = _build_click(sample_rate, freq_hz=1000.0, amplitude=config.volume)
        self._regular_click = _build_click(
            sample_rate, freq_hz=600.0, amplitude=0.6 * config.volume
        )
        self._click_len = len(self._accent_click)

    def current_bar_beat(self) -> tuple[int, int]:
        """Return the current 1-indexed `(bar, beat)` at the current sample position."""
        beat_idx = int((self._sample_pos + 1e-9) / self._samples_per_beat)
        bar = beat_idx // self.config.beats_per_bar + 1
        beat = beat_idx % self.config.beats_per_bar + 1
        return bar, beat

    def render(self, frames: int) -> np.ndarray:
        """Render `frames` mono float32 samples of the metronome click track."""
        if frames <= 0:
            return np.zeros(0, dtype=np.float32)

        out = np.zeros(frames, dtype=np.float32)
        block_start = self._sample_pos
        block_end = block_start + frames

        first_beat = max(0, int((block_start - self._click_len) / self._samples_per_beat))
        last_beat = int(block_end / self._samples_per_beat)

        for beat_idx in range(first_beat, last_beat + 1):
            beat_start = round(beat_idx * self._samples_per_beat)
            beat_end = beat_start + self._click_len
            ov_start = max(block_start, beat_start)
            ov_end = min(block_end, beat_end)
            if ov_start >= ov_end:
                continue
            click = (
                self._accent_click
                if (beat_idx % self.config.beats_per_bar) == 0
                else self._regular_click
            )
            out[ov_start - block_start : ov_end - block_start] += click[
                ov_start - beat_start : ov_end - beat_start
            ]

        self._sample_pos = block_end
        return np.clip(out, -1.0, 1.0, out=out)
