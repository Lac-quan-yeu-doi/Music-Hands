# Contributing

## Local checks

From the repository root, enter `code/` and install the dependencies with
`uv sync`. Run the following from `code/` before committing.

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pymarkdown --config .pymarkdown.json scan README.md CONTRIBUTING.md
uv run pytest
```

Use `uv run ruff format .` to format Python files. Keep gesture recognition
and chord mapping independent of camera capture so they remain testable
without a camera or model file.

## Commits

Prefer small, focused conventional commits, such as
`feat: recognize fingertip gestures` or `fix: handle lost hand tracking`.

Keep model binaries, virtual environments and caches out of version control.
Save generated chat artifacts in the repository's `artifacts/` directory.
