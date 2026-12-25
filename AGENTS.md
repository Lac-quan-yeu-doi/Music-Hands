# Music Hands agent instructions

## Project scope

Music Hands is a Python project that recognizes single-hand gestures from a
webcam and maps them to musical chords. The current stage displays the
recognized chord and its notes. Audio playback, MIDI, and two-hand performance
are future roadmap stages.

The approved two-hand design in `docs/chord-mapping.md` uses the left-hand
shape for the chord family and the right-hand shape for its variation. The
musical input is the pair of hand shapes, regardless of hand position.

Work from the Git repository root (`code/`). Read `README.md` and the relevant
files in `docs/` before changing behavior.

## Code structure

The approved target structure is documented in `docs/project-architecture.md`.
It specifies the shared core, task-group packages, `msh` CLI, guided dataset
pipeline and audio/external-interface boundaries. The following list describes
the current implementation until that reorganization is complete.

- `camera.py` manages OpenCV capture, MediaPipe hand landmarks, and preview UI.
- `gestures.py` handles normalized pinch distances and gesture stabilization.
- `chords.py` defines chord labels, gestures, and musical notes.
- `classifier.py` extracts landmark features and runs learned predictions.
- `collect.py` and `dataset.py` capture, validate, and split labeled samples.
- `train.py` trains and evaluates the classifier against the geometry baseline.
- `app.py` connects camera capture, recognition, stabilization, and chord output.

Source modules live in `src/music_hands/`. Tests live in `tests/`.

## Development conventions

- Use Python 3.11-compatible syntax and manage dependencies with `uv`.
- Follow the Ruff configuration in `pyproject.toml`, including the 100-character
line length, import sorting, and existing formatting conventions.
- Use type annotations and descriptive names consistent with the surrounding code.
- Keep gesture recognition, chord mapping, and classifier logic independently
testable without a webcam or MediaPipe model file.
- Keep training and validation capture takes disjoint. Preserve the feature
version and label order when maintaining classifier JSON compatibility.
- Keep custom gesture identities independent of their musical assignments.
Collection and training use the same gesture names, and runtime loads chord
assignments from the mapping JSON file.
- Update `docs/chord-mapping.md` when gesture or chord mappings change, and keep
the recognition design and training guide aligned with behavior changes.
- Treat `code/` as the entire workspace and the Git repository root. All files
  created by project commands, including datasets, images, models, reports,
  logs, caches and temporary files, must stay inside this directory.
- Default generated outputs to the ignored `artifacts/` directory. Resolve
  output paths before writing and reject paths that escape the workspace.
  Keep generated artifacts, model binaries, environments and caches out of Git.
- Follow the focused conventional commit style described in `CONTRIBUTING.md`.

## Verification

Run `uv sync` to prepare dependencies when needed. Run the following checks
from the repository root before completing changes.

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pymarkdown --config .pymarkdown.json scan AGENTS.md README.md CONTRIBUTING.md docs
uv run pytest
```

Use `uv run ruff format .` to format Python files. Report any checks that fail
or could not be run. Use synthetic landmarks or mocked camera frames for
automated recognition tests.

Treat workspace containment as a required verification check. Run tests from
`code/` so their temporary output stays in the ignored `.pytest-tmp/` directory.

## Git Workflow

- Commit changes after completing each meaningful, self-contained unit of work.
- Create a commit whenever a feature, bug fix, refactoring, or significant improvement is implemented and verified.
- Keep commits atomic, focused, and logically grouped.
- Run relevant tests and validation before committing.
- Review the staged changes before creating a commit.
- Follow the Conventional Commits specification.
- Always use the configured Git author and committer identity. Never override the configured username or email.
- Do not automatically append AI co-author or generated-by trailers, unless required by project policy.
- Do not commit credentials, secrets, temporary files, generated artifacts, or unrelated changes.
- Do not amend existing commits, or rewrite Git history without explicit permission.
- Update project progress and memory files at meaningful checkpoints and record relevant commit hashes.
- Before completing a development task, ensure all verified changes belonging to that task are committed. 

## Git Commit Policy

- Always use the configured Git author and committer identity.
- Never override `user.name` or `user.email`.
- Never set custom `GIT_AUTHOR_*` or `GIT_COMMITTER_*` environment variables.
- Preserve any attribution required by the project's policies.
- Never rewrite Git history without explicit user permission.
