"""Rhythm pattern parsing, presets, config loading, and sample-accurate scheduling."""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from music_hands.core.workspace import resolve_workspace_path

MIN_BPM = 40.0
MAX_BPM = 240.0
DEFAULT_BPM = 100.0
DEFAULT_STEPS_PER_BEAT = 2
DEFAULT_ACCENT_GAIN = 1.25


class RhythmStep(StrEnum):
    """Supported step symbols in a rhythm pattern."""

    ACCENT = "X"
    HIT = "x"
    SUSTAIN = "-"
    REST = "."


_STEP_BY_SYMBOL: dict[str, RhythmStep] = {step.value: step for step in RhythmStep}


@dataclass(frozen=True)
class RhythmPattern:
    """Validated rhythm pattern with tempo and subdivision settings."""

    steps: tuple[RhythmStep, ...]
    bpm: float = DEFAULT_BPM
    steps_per_beat: int = DEFAULT_STEPS_PER_BEAT
    name: str = "custom"
    accent_gain: float = DEFAULT_ACCENT_GAIN

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("Rhythm pattern must contain at least one step")
        if not (MIN_BPM <= self.bpm <= MAX_BPM):
            raise ValueError(f"BPM must be between {MIN_BPM:g} and {MAX_BPM:g}, got {self.bpm}")
        if self.steps_per_beat < 1:
            raise ValueError(f"steps_per_beat must be at least 1, got {self.steps_per_beat}")
        if self.accent_gain <= 0:
            raise ValueError(f"accent_gain must be positive, got {self.accent_gain}")

    def step_duration_samples(self, sample_rate: int) -> float:
        """Return the exact (possibly fractional) number of samples per step."""
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        return (sample_rate * 60.0 / self.bpm) / self.steps_per_beat

    def step_at_sample(self, sample_index: int, sample_rate: int) -> tuple[int, RhythmStep]:
        """Return `(global_step_index, step)` for a given sample index."""
        if sample_index < 0:
            raise ValueError(f"sample_index must be non-negative, got {sample_index}")
        step_dur = self.step_duration_samples(sample_rate)
        global_step = int(sample_index // step_dur)
        return global_step, self.steps[global_step % len(self.steps)]

    def iter_block_segments(
        self, start_sample: int, frames: int, sample_rate: int
    ) -> list[tuple[int, int, int, RhythmStep, bool]]:
        """Split `[start_sample, start_sample + frames)` into step-aligned segments.

        Returns a list of `(offset, length, global_step, step, is_step_start)` tuples.
        """
        if frames <= 0:
            return []
        step_dur = self.step_duration_samples(sample_rate)
        segments: list[tuple[int, int, int, RhythmStep, bool]] = []
        offset = 0
        while offset < frames:
            abs_sample = start_sample + offset
            global_step = int(abs_sample // step_dur)
            step = self.steps[global_step % len(self.steps)]
            is_step_start = abs_sample == int(global_step * step_dur) or (
                offset == 0 and abs_sample == 0
            )
            # More generally, a step starts at `abs_sample` iff `global_step` changed
            # from `abs_sample - 1` (or `abs_sample == 0`).
            if abs_sample > 0:
                prev_step = int((abs_sample - 1) // step_dur)
                is_step_start = global_step != prev_step
            next_boundary = math.ceil((global_step + 1) * step_dur)
            # Ensure we advance at least 1 sample and do not exceed `frames`.
            seg_end = min(frames, max(offset + 1, next_boundary - start_sample))
            segments.append((offset, seg_end - offset, global_step, step, is_step_start))
            offset = seg_end
        return segments


RHYTHM_PRESETS: dict[str, tuple[str, int]] = {
    "straight": ("X . x . X . x .", 2),
    "strum": ("X - x x - x x -", 2),
    "pulse": ("X . x . x . x .", 2),
    "ballad": ("X - - - x - - -", 2),
}


def parse_pattern_string(
    pattern: str,
    *,
    bpm: float = DEFAULT_BPM,
    steps_per_beat: int = DEFAULT_STEPS_PER_BEAT,
    name: str = "custom",
    accent_gain: float = DEFAULT_ACCENT_GAIN,
) -> RhythmPattern:
    """Parse an inline rhythm pattern string such as `'X . x - x . x -'`."""
    compact = "".join(pattern.split())
    if not compact:
        raise ValueError("Rhythm pattern string must not be empty")
    steps: list[RhythmStep] = []
    for char in compact:
        step = _STEP_BY_SYMBOL.get(char)
        if step is None:
            valid = ", ".join(_STEP_BY_SYMBOL)
            raise ValueError(f"Invalid rhythm step {char!r}; expected one of: {valid}")
        steps.append(step)
    return RhythmPattern(
        steps=tuple(steps),
        bpm=bpm,
        steps_per_beat=steps_per_beat,
        name=name,
        accent_gain=accent_gain,
    )


def load_rhythm_file(path: str | Path, *, bpm_override: float | None = None) -> RhythmPattern:
    """Load and validate a rhythm pattern from a JSON or TOML file inside `code/`."""
    resolved = resolve_workspace_path(path)
    if not resolved.is_file():
        raise ValueError(f"Rhythm config file not found: {resolved}")
    suffix = resolved.suffix.lower()
    raw_text = resolved.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix == ".toml":
        data = tomllib.loads(raw_text)
    else:
        raise ValueError(f"Unsupported rhythm config format {suffix!r}; use .json or .toml")

    if not isinstance(data, dict):
        raise ValueError("Rhythm config must be a JSON/TOML object")
    pattern_raw = data.get("pattern")
    if not isinstance(pattern_raw, str):
        raise ValueError("Rhythm config must include a string 'pattern' field")

    bpm = float(bpm_override if bpm_override is not None else data.get("bpm", DEFAULT_BPM))
    steps_per_beat = int(data.get("steps_per_beat", DEFAULT_STEPS_PER_BEAT))
    name = str(data.get("name", resolved.stem))
    accent_gain = float(data.get("accent_gain", DEFAULT_ACCENT_GAIN))
    return parse_pattern_string(
        pattern_raw,
        bpm=bpm,
        steps_per_beat=steps_per_beat,
        name=name,
        accent_gain=accent_gain,
    )


def resolve_rhythm(spec: str, *, bpm: float | None = None) -> RhythmPattern:
    """Resolve a rhythm preset name, JSON/TOML file path, or inline pattern string."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Rhythm specification must not be empty")

    lowered = cleaned.lower()
    if lowered in RHYTHM_PRESETS:
        preset_pattern, preset_spb = RHYTHM_PRESETS[lowered]
        return parse_pattern_string(
            preset_pattern,
            bpm=bpm if bpm is not None else DEFAULT_BPM,
            steps_per_beat=preset_spb,
            name=lowered,
        )

    looks_like_path = lowered.endswith((".json", ".toml")) or "/" in cleaned or "\\" in cleaned
    if looks_like_path:
        return load_rhythm_file(cleaned, bpm_override=bpm)

    return parse_pattern_string(
        cleaned,
        bpm=bpm if bpm is not None else DEFAULT_BPM,
    )
