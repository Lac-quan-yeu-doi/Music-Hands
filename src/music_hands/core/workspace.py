"""Resolve generated output paths within the Music Hands checkout."""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = WORKSPACE_ROOT / "artifacts"


def workspace_output(path: Path) -> Path:
    """Reject output paths that resolve outside the project root."""
    if not (WORKSPACE_ROOT / "pyproject.toml").is_file():
        raise ValueError("Run Music Hands from its source checkout to generate files")
    destination = (WORKSPACE_ROOT / path).resolve()
    if not destination.is_relative_to(WORKSPACE_ROOT):
        raise ValueError(f"Output must stay inside the code workspace: {path}")
    return destination
