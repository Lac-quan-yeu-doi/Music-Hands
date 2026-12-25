"""Workspace path containment and default artifact locations."""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_MODELS_DIR = DEFAULT_ARTIFACTS_DIR / "models"
ACTIVE_MODEL_FILENAME = "active.json"


def get_workspace_root() -> Path:
    """Return the repository workspace root (`code/`)."""
    return WORKSPACE_ROOT


def resolve_workspace_path(path: Path, workspace_root: Path | None = None) -> Path:
    """Resolve `path` and reject any location escaping the workspace root."""
    root = (workspace_root or get_workspace_root()).resolve()
    candidate = path if path.is_absolute() else root / path
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path must stay inside workspace {root}: {path}")
    return resolved


def validate_run_id(run_id: str) -> str:
    """Ensure a run identifier is a single safe path segment."""
    cleaned = run_id.strip()
    if (
        not cleaned
        or cleaned != run_id
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
    ):
        raise ValueError(f"Invalid run id: {run_id!r}")
    return cleaned


def to_workspace_relative(path: Path, workspace_root: Path | None = None) -> str:
    """Format a path inside the workspace as a POSIX relative path string."""
    root = (workspace_root or get_workspace_root()).resolve()
    resolved = resolve_workspace_path(path, root)
    return resolved.relative_to(root).as_posix()
