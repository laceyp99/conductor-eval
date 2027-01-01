# Development

## Set up and validate

Create the locked environment from the
[installation instructions](getting-started.md#installation), then run the full
local validation:

```powershell
uv run --locked --all-extras ruff format --check .
uv run --locked --all-extras ruff check .
uv run --locked --all-extras pytest -q
uv build
```

CI runs the same four commands on Python 3.12. It does not build the docs, so
[build them locally](#documentation-preview) when you change them.

The tests never contact a provider. Do not run paid providers as validation, or
commit generated evaluations, credentials, build artifacts, or planning files.

To update every dependency, run `uv lock --upgrade`, review the lockfile diff,
and validate again. Conductor Core is pinned to a commit, so it only moves when
you change that commit in `pyproject.toml` and run `uv lock`. Do not edit
`uv.lock` by hand.

## Documentation preview

```powershell
uv run --locked --group docs mkdocs serve
```

The site opens at [http://127.0.0.1:8000/](http://127.0.0.1:8000/). To check for
broken links without starting a server:

```powershell
uv run --locked --group docs mkdocs build --strict
```

## Code layout

- `src/conductor_eval/evaluator.py`: evaluation orchestration and saved results.
- `src/conductor_eval/cases.py`: `EvaluationCase`, its validation, and the list of available checks.
- `src/conductor_eval/checks.py`: deterministic MIDI checks.
- `src/conductor_eval/midi.py`: MIDI helpers used by the checks.
- `src/conductor_eval/outcomes.py`: the overall status shared by the evaluator and dashboard.
- `src/conductor_eval/paths.py`: data and output paths.
- `src/conductor_eval/analysis.py`: optional dashboard and exports.
- `src/conductor_eval/chord_analysis.py`: the dashboard's Chord Analysis tab.
- `scripts/`: runnable evaluations to edit: two local, one paid.
- `tests/`: evaluator, checks, paths, boundaries, analysis, and safeguards.

Generation must continue to go through the public `LoopGenerationEngine`.
Provider routing and generation artifacts belong to `conductor-core`.
