# Contributing

## Local checks

Install the dependencies with `uv sync`. Run the following from the repository
root before committing.

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pymarkdown --config .pymarkdown.json scan AGENTS.md README.md CONTRIBUTING.md docs
uv run pytest
```

Use `uv run ruff format .` to format Python files. Keep gesture recognition
and chord mapping independent of camera capture so they remain testable
without a camera or model file.

Update the [mapping reference](docs/chord-mapping.md) whenever chord labels or
their gestures change. Keep the recognition design and training guide aligned
with implementation changes.

## Commits

Prefer small, focused conventional commits, such as
`feat: recognize fingertip gestures` or `fix: handle lost hand tracking`.

Keep model binaries, virtual environments and caches out of version control.
Save generated chat artifacts in the sibling `../artifacts/` directory outside
the Git repository.
