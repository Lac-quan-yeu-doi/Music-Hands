"""Workspace containment and default artifact path helpers."""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACTS_DIR = WORKSPACE_ROOT / "artifacts"


def workspace_root() -> Path:
    """Return the resolved repository workspace root (`code/`)."""
    return WORKSPACE_ROOT.resolve()


def default_artifacts_dir() -> Path:
    """Return the default `artifacts/` directory inside the workspace."""
    return workspace_root() / "artifacts"


def resolve_workspace_path(path: str | Path, *, root: Path | None = None) -> Path:
    """Resolve a path and reject any target outside the workspace root."""
    workspace = (root or WORKSPACE_ROOT).resolve()
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()
    if not resolved.is_relative_to(workspace):
        raise ValueError(f"Path {path!s} escapes workspace root {workspace}")
    return resolved


def resolve_output_path(
    path: str | Path | None,
    default_relative: str | Path,
    *,
    root: Path | None = None,
) -> Path:
    """Resolve an output path inside the workspace, defaulting under `artifacts/`."""
    workspace = (root or WORKSPACE_ROOT).resolve()
    if path is None:
        default_candidate = Path(default_relative)
        if not default_candidate.is_absolute() and default_candidate.parts[:1] != ("artifacts",):
            default_candidate = Path("artifacts") / default_candidate
        return resolve_workspace_path(default_candidate, root=workspace)
    return resolve_workspace_path(path, root=workspace)
