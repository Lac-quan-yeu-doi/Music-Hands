"""Unit tests for beat and bar indicator display and app HUD integration."""

import pytest

from music_hands.core.display import BeatBarStatus, BeatBarTracker, format_beat_bar_line


def test_beat_bar_tracker_validation() -> None:
    """Reject out-of-range BPM or beats_per_bar."""
    with pytest.raises(ValueError, match="bpm"):
        BeatBarTracker(bpm=39.9)
    with pytest.raises(ValueError, match="bpm"):
        BeatBarTracker(bpm=240.1)
    with pytest.raises(ValueError, match="beats_per_bar"):
        BeatBarTracker(beats_per_bar=0)
    with pytest.raises(ValueError, match="beats_per_bar"):
        BeatBarTracker(beats_per_bar=13)


def test_beat_bar_tracker_progression() -> None:
    """Track 1-indexed bar and beat across timestamps."""
    tracker = BeatBarTracker(bpm=120.0, beats_per_bar=4)  # 500 ms per beat
    assert tracker.update(0) == BeatBarStatus(bar=1, beat=1, beats_per_bar=4, bpm=120.0)
    assert tracker.update(499) == BeatBarStatus(bar=1, beat=1, beats_per_bar=4, bpm=120.0)
    assert tracker.update(500) == BeatBarStatus(bar=1, beat=2, beats_per_bar=4, bpm=120.0)
    assert tracker.update(1500) == BeatBarStatus(bar=1, beat=4, beats_per_bar=4, bpm=120.0)
    assert tracker.update(2000) == BeatBarStatus(bar=2, beat=1, beats_per_bar=4, bpm=120.0)
    assert tracker.update(-100) == BeatBarStatus(bar=1, beat=1, beats_per_bar=4, bpm=120.0)


def test_format_beat_bar_line() -> None:
    """Format BeatBarStatus into a clear HUD string."""
    status = BeatBarStatus(bar=1, beat=2, beats_per_bar=4, bpm=100.0)
    assert format_beat_bar_line(status) == "Bar 1 | Beat 2/4 (100 BPM)  [. * . .]"

    fractional = BeatBarStatus(bar=3, beat=1, beats_per_bar=3, bpm=95.5)
    assert format_beat_bar_line(fractional) == "Bar 3 | Beat 1/3 (95.5 BPM)  [* . .]"
