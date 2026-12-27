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
