"""Workspace path containment helpers for Music Hands."""

from __future__ import annotations

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = WORKSPACE_ROOT / "artifacts"


def resolve_workspace_path(path: Path) -> Path:
    """Resolve an input path and verify it stays within WORKSPACE_ROOT."""
    root = WORKSPACE_ROOT.resolve()
    candidate = path if path.is_absolute() else Path.cwd() / path
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path {path} escapes workspace {root}")
    return resolved


def workspace_output(path: Path) -> Path:
    """Resolve an output path inside WORKSPACE_ROOT, rejecting escapes."""
    root = WORKSPACE_ROOT.resolve()
    candidate = path if path.is_absolute() else root / path
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Output path {path} escapes workspace {root}")
    return resolved
