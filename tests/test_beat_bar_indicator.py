"""Unit tests for beat and bar indicator display and app HUD integration."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from music_hands import app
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


def test_app_run_includes_beat_bar_hud_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Include formatted beat/bar HUD line in show_frame when beat_status_provider is given."""
    captured_lines: list[tuple[str, ...]] = []
    fake_frames = [
        SimpleNamespace(image="frame0", points=None, timestamp=0),
        SimpleNamespace(image="frame1", points=None, timestamp=500),
    ]

    @contextmanager
    def fake_open_hand_camera(*_args: object, **_kwargs: object):
        yield iter(fake_frames)

    def fake_show_frame(_window: str, _image: object, lines: tuple[str, ...]) -> int:
        captured_lines.append(lines)
        return ord("q") if len(captured_lines) >= 2 else 0

    import music_hands.camera as camera_mod

    monkeypatch.setattr(camera_mod, "open_hand_camera", fake_open_hand_camera)
    monkeypatch.setattr(camera_mod, "show_frame", fake_show_frame)

    tracker = BeatBarTracker(bpm=120.0, beats_per_bar=4)
    app.run(
        camera_index=0,
        model=Path("dummy.task"),
        threshold=0.05,
        stable_ms=100,
        beat_status_provider=tracker.update,
    )

    assert len(captured_lines) == 2
    assert "Bar 1 | Beat 1/4 (120 BPM)  [* . . .]" in captured_lines[0]
    assert "Bar 1 | Beat 2/4 (120 BPM)  [. * . .]" in captured_lines[1]


def test_app_run_omits_beat_bar_hud_line_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omit beat/bar HUD line when beat_status_provider is None or returns None."""
    captured_lines: list[tuple[str, ...]] = []
    fake_frames = [SimpleNamespace(image="frame0", points=None, timestamp=0)]

    @contextmanager
    def fake_open_hand_camera(*_args: object, **_kwargs: object):
        yield iter(fake_frames)

    def fake_show_frame(_window: str, _image: object, lines: tuple[str, ...]) -> int:
        captured_lines.append(lines)
        return ord("q")

    import music_hands.camera as camera_mod

    monkeypatch.setattr(camera_mod, "open_hand_camera", fake_open_hand_camera)
    monkeypatch.setattr(camera_mod, "show_frame", fake_show_frame)

    app.run(
        camera_index=0,
        model=Path("dummy.task"),
        threshold=0.05,
        stable_ms=100,
        beat_status_provider=lambda _ts: None,
    )

    assert len(captured_lines) == 1
    assert not any(line.startswith("Bar ") for line in captured_lines[0])
