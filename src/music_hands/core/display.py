"""Per-hand recognition status formatting for camera preview HUD."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HandDisplayStatus:
    """Display state for a single hand's recognized pose and stability."""

    hand_label: str
    pose: str | None = None
    is_stable: bool = False
    present: bool = False


def format_hand_status(
    hand_label: str,
    pose: str | None,
    is_stable: bool,
    present: bool,
) -> str:
    """Format a single hand's pose and stability state for HUD display."""
    if not present:
        return f"{hand_label}: absent (lost)"
    pose_text = pose if pose else "none"
    stability_text = "stable" if is_stable else "stabilizing"
    return f"{hand_label}: {pose_text} ({stability_text})"


def format_per_hand_lines(
    left_status: HandDisplayStatus,
    right_status: HandDisplayStatus,
) -> tuple[str, str]:
    """Format HUD lines for both left and right hands."""
    return (
        format_hand_status(
            left_status.hand_label,
            left_status.pose,
            left_status.is_stable,
            left_status.present,
        ),
        format_hand_status(
            right_status.hand_label,
            right_status.pose,
            right_status.is_stable,
            right_status.present,
        ),
    )


@dataclass(frozen=True)
class BeatBarStatus:
    """Current beat and bar state for HUD display."""

    bar: int
    beat: int
    beats_per_bar: int
    bpm: float


class BeatBarTracker:
    """Track 1-indexed bar and beat from millisecond timestamps."""

    MIN_BPM = 40.0
    MAX_BPM = 240.0
    MIN_BEATS_PER_BAR = 1
    MAX_BEATS_PER_BAR = 12

    def __init__(self, bpm: float = 100.0, beats_per_bar: int = 4) -> None:
        if not (self.MIN_BPM <= bpm <= self.MAX_BPM):
            raise ValueError(f"bpm must be between {self.MIN_BPM} and {self.MAX_BPM}, got {bpm}")
        if not (self.MIN_BEATS_PER_BAR <= beats_per_bar <= self.MAX_BEATS_PER_BAR):
            raise ValueError(
                f"beats_per_bar must be between {self.MIN_BEATS_PER_BAR} "
                f"and {self.MAX_BEATS_PER_BAR}, got {beats_per_bar}"
            )
        self.bpm = float(bpm)
        self.beats_per_bar = beats_per_bar
        self._beat_duration_ms = 60_000.0 / self.bpm

    def update(self, timestamp_ms: int) -> BeatBarStatus:
        """Return 1-indexed BeatBarStatus for the given timestamp in milliseconds."""
        elapsed_ms = max(0, timestamp_ms)
        total_beats = int(elapsed_ms // self._beat_duration_ms)
        bar = (total_beats // self.beats_per_bar) + 1
        beat = (total_beats % self.beats_per_bar) + 1
        return BeatBarStatus(
            bar=bar,
            beat=beat,
            beats_per_bar=self.beats_per_bar,
            bpm=self.bpm,
        )


def format_beat_bar_line(status: BeatBarStatus) -> str:
    """Format beat and bar status as a camera preview HUD line."""
    bpm_text = str(int(status.bpm)) if float(status.bpm).is_integer() else f"{status.bpm:g}"
    markers = " ".join("*" if i == status.beat else "." for i in range(1, status.beats_per_bar + 1))
    return f"Bar {status.bar} | Beat {status.beat}/{status.beats_per_bar} ({bpm_text} BPM)  [{markers}]"
