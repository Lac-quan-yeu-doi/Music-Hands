"""Unit tests for per-hand recognition display formatting."""

from music_hands.core.display import (
    HandDisplayStatus,
    format_hand_status,
    format_per_hand_lines,
)


def test_format_hand_status_present_stable() -> None:
    assert format_hand_status("Left", "pinch_index", is_stable=True, present=True) == (
        "Left: pinch_index (stable)"
    )


def test_format_hand_status_present_stabilizing() -> None:
    assert format_hand_status("Right", "open_palm", is_stable=False, present=True) == (
        "Right: open_palm (stabilizing)"
    )


def test_format_hand_status_present_no_pose() -> None:
    assert format_hand_status("Left", None, is_stable=False, present=True) == (
        "Left: none (stabilizing)"
    )


def test_format_hand_status_absent_lost() -> None:
    assert format_hand_status("Right", "fist", is_stable=True, present=False) == (
        "Right: absent (lost)"
    )


def test_format_per_hand_lines_single_and_two_hand() -> None:
    left = HandDisplayStatus("Left", pose="pinch_index", is_stable=True, present=True)
    right = HandDisplayStatus("Right", pose=None, is_stable=False, present=False)
    assert format_per_hand_lines(left, right) == (
        "Left: pinch_index (stable)",
        "Right: absent (lost)",
    )


def test_app_run_renders_per_hand_hud_lines(monkeypatch, tmp_path) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    from music_hands import app, camera

    frames = [
        SimpleNamespace(
            image="img1", points=[(0.0, 0.0, 0.0)] * 21, timestamp=0, handedness="Left"
        ),
        SimpleNamespace(image="img2", points=None, timestamp=100),
    ]
    captured_lines: list[tuple[str, ...]] = []

    @contextmanager
    def fake_open_hand_camera(*_args, **_kwargs):
        yield iter(frames)

    def fake_show_frame(_window, _image, lines):
        captured_lines.append(lines)
        return ord("q") if len(captured_lines) == 2 else 0

    monkeypatch.setattr(camera, "open_hand_camera", fake_open_hand_camera)
    monkeypatch.setattr(camera, "show_frame", fake_show_frame)
    monkeypatch.setattr(app, "recognize_pinch", lambda _pts, _thr: None)

    app.run(0, tmp_path / "model.task", threshold=0.25, stable_ms=0)

    assert len(captured_lines) == 2
    assert "Left: none (stabilizing)" in captured_lines[0]
    assert "Right: absent (lost)" in captured_lines[0]
    assert "Left: absent (lost)" in captured_lines[1]
    assert "Right: absent (lost)" in captured_lines[1]
