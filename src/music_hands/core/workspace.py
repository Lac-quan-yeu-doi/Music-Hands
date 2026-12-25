"""Workspace path containment helpers for Music Hands."""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


def workspace_root() -> Path:
    """Return the resolved Music Hands repository root (`code/`)."""
    return WORKSPACE_ROOT


def default_artifacts_dir(root: Path | None = None) -> Path:
    """Return the default `artifacts/` directory inside the workspace."""
    base = (root or workspace_root()).resolve()
    return base / "artifacts"


def resolve_workspace_path(path: Path | str, *, root: Path | None = None) -> Path:
    """Resolve `path` inside `root` and reject paths escaping the workspace."""
    base = (root or workspace_root()).resolve()
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Output path escapes workspace {base}: {path}")
    return resolved
