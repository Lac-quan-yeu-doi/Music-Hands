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
