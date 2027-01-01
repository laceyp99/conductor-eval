# Getting started

## Prerequisites

- Python 3.11 or newer (3.12 is what CI tests)
- [uv](https://docs.astral.sh/uv/) 0.11.16 or newer, or pip
- Git, because `conductor-core` installs from its GitHub repository
- At least one model source:
    - a running [Ollama](https://ollama.com/) server for free local models. Set
      `OLLAMA_API_HOST_ADDRESS` if it isn't at `http://localhost:11434`.
    - or a cloud API key in the `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or
      `GEMINI_API_KEY` environment variable. Cloud requests cost money.
      Eval [doesn't support OpenRouter](evaluation.md#model-selection).

## Installation

### Install with uv

From the `conductor-eval` project directory, create the locked environment with
the dashboard and development tools:

```powershell
uv sync --locked --all-extras
```

Contributors should continue with [Development](development.md) for the
validation commands.

### Install with pip

On Windows, use the virtual environment's interpreter explicitly:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dashboard,dev]"
```

For a base installation without the dashboard or development tools, replace the
last line with `.\.venv\Scripts\python.exe -m pip install .`

To add the documentation tools, run
`.\.venv\Scripts\python.exe -m pip install --group docs` (needs pip 25.1 or newer).

pip ignores `uv.lock` and resolves versions from `pyproject.toml`, so its
environment can differ from the locked one.

## Run a first evaluation

Start Ollama and run `ollama pull llama3.2:1b`. Then save this as
`first_eval.py`. It requests six loops: three roots in two default scales.

```python
from conductor_eval import EvaluationCase, Evaluator

evaluator = Evaluator(temperature=0.0)

quarter_notes = EvaluationCase(
    name="Quarter notes",
    prompt="an arpeggiator using only quarter notes",
    test_params={"duration": {"duration": "quarter"}},
)
results = evaluator.evaluate(
    cases=[quarter_notes],
    roots=["C", "G", "D"],
    models=["llama3.2:1b"],
    run_name="my_first_eval",
)
```

```powershell
uv run --locked --all-extras python first_eval.py
```

!!! warning "Always pass `models`"
    Without it, Eval runs every OpenAI, Anthropic and Google model in Core's
    catalog as well as your local ones, and the cloud requests cost money.

If you get an `Unknown model or provider` error, Ollama isn't running or the model
isn't installed.

Next, [open the run in the dashboard](analysis.md#launch-the-dashboard) or read
the [evaluation guide](evaluation.md) to write your own cases.

### Example scripts

Two use local models only:

- `scripts/chord_progression_eval.py`: two major and two minor block-triad
  progressions in C. Four loops with `llama3.2:1b`.
- `scripts/test_eval.py`: a template to edit for your own settings. Eight loops
  with `llama3.2:1b` and `granite4.1:3b`.

```powershell
uv run --locked --all-extras python scripts/chord_progression_eval.py
```

The third, `scripts/cloud_eval.py`, compares cloud models at every reasoning
setting. **It costs money**: as written, it makes about 1,000 paid requests. Edit
its models, cases and roots before you run it.

It asks for the exact phrase `RUN CLOUD EVALUATION` first. Any other input,
including just pressing Enter, stops it before it creates files or calls a
provider. To protect your own paid scripts the same way, call
`conductor_eval.confirm_direct_evaluation()` and stop if it returns `False`.

## Data Directory

By default, Eval saves runs under `~/.conductor/eval/evaluations/`, wherever you
start it from. Conductor projects share the `~/.conductor` root, and Eval uses
its `eval` folder. The first of these that is set wins:

1. `CONDUCTOR_EVAL_HOME`: the complete Eval data directory.
2. `CONDUCTOR_HOME`: the shared root; Eval appends `eval`.
3. The default, `~/.conductor/eval`.

```powershell
# Move every Conductor project's data.
$env:CONDUCTOR_HOME = "D:\ConductorData"
# Runs go to D:\ConductorData\eval\evaluations

# Or move Eval's data alone.
$env:CONDUCTOR_EVAL_HOME = "D:\ConductorEvalData"
# Runs go to D:\ConductorEvalData\evaluations
```

Both variables expand `~`. A relative path resolves against the current
directory. `Evaluator(output_dir=...)` overrides all of these and writes runs
directly into the directory you give it.

Runs can grow large because each keeps Core's own copy of every generation
beside the results. Eval never deletes runs, so remove the ones you no longer
need by hand.
