<div align="center">
  <img src="app/readme-logo.png" alt="Conductor Eval Logo" width="50%">
</div>

**Conductor Eval** measures how well AI models generate MIDI loops against musical
constraints. It runs evaluations through the public [conductor-core](https://github.com/laceyp99/conductor-core) engine,
applies deterministic MIDI checks, saves results, and provides an optional
**Plotly Dash** dashboard for analysis.

## Setup

With [uv](https://docs.astral.sh/uv/) installed, create the locked environment
from the project directory:

```powershell
uv sync --locked --all-extras
```

Then follow [getting started](docs/getting-started.md) to run a first evaluation
with a local model.

## Documentation

- [Getting started](docs/getting-started.md): install, first evaluation, data locations
- [Evaluation guide](docs/evaluation.md): cases, models, checks, and saved results
- [Analysis](docs/analysis.md): the results dashboard
- [Development](docs/development.md): validation and code layout
- [Changelog](CHANGELOG.md)

To browse the docs as a site, run the command below and open
[http://127.0.0.1:8000/](http://127.0.0.1:8000/).

```powershell
uv run --locked --group docs mkdocs serve
```
