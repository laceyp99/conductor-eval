# Evaluation guide

Eval owns orchestration, deterministic checks, and result reporting. Core owns
generation and provider routing.

```mermaid
flowchart LR
    prompt[Prompt and musical constraints] --> evaluator[Evaluator]
    evaluator --> engine[LoopGenerationEngine]
    engine --> generation[Generated MIDI loop]
    generation --> checks[Deterministic MIDI checks]
    generation --> artifacts[Saved run artifacts]
    checks --> results[Pass/fail results]
    artifacts --> results
    results --> dashboard[Optional Dash analysis]
```

## Evaluator

### Basic Evaluation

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
    roots=["C", "G"],
    models="openai",
    run_name="quarter_note_test",
)
```

By default, the evaluator runs each case in major and minor for every root. Core sends the model the key, the key's scale notes, and your prompt:

```text
Key: C major
Scale notes: C, D, E, F, G, A, B

an arpeggiator using only quarter notes.
```

Each result records the case name separately from the original prompt.
See `messages.json` for the message the model received.

### Multiple cases

Pass a list of `EvaluationCase` objects to `evaluate(cases=...)`. Each case
requires a nonblank name and prompt, plus explicit `test_params`. Case names
must be unique after trimming whitespace and ignoring capitalization.
Eval validates all cases before creating the run directory or requesting
generation.

```python
minor_chords = EvaluationCase(
    name="Minor i-VI-III-VII",
    prompt="Play sustained block triads on i-VI-III-VII, one per bar",
    scales=("minor",),
    test_params={
        "chord_progression": {
            "progression": ["i", "VI", "III", "VII"],
            "beats_per_chord": 4,
            "strict": True,
        },
        "chord_release": {"beats_per_chord": 4, "chord_count": 4},
    },
)
results = evaluator.evaluate(
    cases=[quarter_notes, minor_chords],
    roots=["C", "G"],
    models=["llama3.2:1b"],
    run_name="mixed_cases",
)
```

Roots apply across the run. Here the first case uses both default scales
and the second only minor. That gives three case and scale combinations
per root, or six generation tasks for one model. Each additional model
runs its own matrix for each applicable reasoning setting. With
`batch_size=4`, those six tasks would request 24 loops.

### Model Selection

The `models` parameter accepts several formats:

| Value | Description |
|-------|-------------|
| `"all"` | All models from all providers (cloud + Ollama) |
| `"openai"` | All OpenAI models |
| `"anthropic"` | All Anthropic models |
| `"google"` | All Google Gemini models |
| `"ollama"` | All local Ollama models |
| `["gpt-5", "claude-sonnet-4-6"]` | Specific models by name |

Eval resolves each model name to its provider from Core's model catalog, or to
Ollama for local models, and passes both to Conductor Core with every generation
request. Core routes the request to that provider and records it with its
generation artifacts.

### Testing Reasoning Variations

When `test_reasoning=True`, the evaluator tests all thinking modes and effort levels for compatible models:

```python
results = evaluator.evaluate(
    cases=[minor_chords],
    roots=["C", "G"],
    models=["o3", "claude-sonnet-4-5"],
    run_name="reasoning_test",
    test_reasoning=True,
)
```

| Provider | Model Type | Variations |
|----------|------------|------------|
| OpenAI | `gpt-5.x` and `o`-series reasoning models | effort levels only; current families use `none` to `xhigh`, `minimal` to `high`, or `low` to `high` depending on model |
| Anthropic | Claude 4.x reasoning models | either effort levels only for Claude 5 models, `claude-opus-4-8`, `claude-opus-4-7`, `claude-opus-4-6`, `claude-sonnet-4-6`, or `standard` / `w_reasoning` toggle for other reasoning-capable Claude 4.x models |
| Google | Gemini 3.x and 2.5 reasoning models | Gemini 3.x uses effort levels; Gemini 2.5 models use `standard` / `w_reasoning` toggle |
| Ollama | All | standard only in the evaluator |

### Configuring Tests

The keys of `test_params` select the checks. Eval adds `scale` to every case.
Use `test_params={}` for scale alone, or `test_params={"polyphony": {}}`
for scale and the default two-voice minimum.

| Test | Description | Parameters |
|------|-------------|----------------|
| `scale` | Validates notes belong to the specified scale | Uses the task root and scale |
| `duration` | Validates note durations match expected value | Set `duration`, e.g. `quarter`, `eighth`, `sixteenth`, `half`, `whole` |
| `monophony` | Validates that completed notes never overlap | Use `{}` |
| `polyphony` | Validates that the MIDI reaches a minimum number of simultaneous voices | Set `min_voices` in `test_params` (default: `2`) |
| `chord_progression` | Validates the diatonic chord in each fixed harmonic span, read from the notes that start in it. Block and rolled chords pass and a melody over the chord is ignored; a chord held over from an earlier span or entering early fails; chord length is left to `chord_release` | Set `progression` (Roman numerals `I` to `VII`; case is ignored and chord quality comes from the scale, so `v` in a minor key is a minor chord; add `7` or `maj7` for the scale's seventh chords, such as `ii7` or `Imaj7`) and optional `beats_per_chord`/`strict` in `test_params`; root and scale are supplied automatically |
| `harmonic_rhythm` | Validates that completed notes begin only at the expected beat positions | Set `expected_onsets` in `test_params` |
| `chord_event_positions` | Validates that every completed note uses an expected start/end beat pair | Set `expected_starts` and `expected_ends` in `test_params` |
| `chord_spans` | Validates that every chord span holds a chord: at least `min_voices` of the notes starting in the span sound together at some moment | Set `beats_per_chord`, `chord_count`, and optional `min_voices` (default: `3`) in `test_params` |
| `chord_release` | Validates that the chord in every span ends when the span ends; a melody over it is ignored | Set `beats_per_chord` and `chord_count` in `test_params` |
| `chord_roll` | Validates that every chord span is staggered: the span's chord begins at two or more different times, and a melody over a block chord doesn't count | Set `beats_per_chord` and `chord_count` in `test_params` |

### Grading Chord Progressions

`harmonic_rhythm` and `chord_event_positions` grade exact note positions, so
they suit prompts like "block chords on every beat". The span checks
(`chord_spans`, `chord_release`, `chord_roll`) and `chord_progression` instead
split the loop into spans of `beats_per_chord` beats, so block, rolled, and
re-struck chords can all be graded. Give each span check the same values, such
as `{"beats_per_chord": 4, "chord_count": 4}` for one chord per bar, and leave
out `chord_release` for re-struck or rhythmic chords.

A note belongs to the span it starts in. A chord held over from an earlier span
leaves the later span empty, and a chord that starts early, even a sixteenth
before the bar line, counts toward the earlier span. Both fail, so the checks
grade the chord rhythm the prompt asked for.

Core writes chords and melody to one MIDI track, so `chord_progression`,
`chord_release`, and `chord_roll` find each span's chord by its shape: the
largest group of notes that end together. If two or more of them start together
first, they are a block chord and later notes are melody; otherwise the chord is
rolled and the whole group counts. A chord tone cut short because the melody
repeats its pitch still counts as held. Two cases stay ambiguous in MIDI:

- A melody note held from the chord's first tick to its release counts as a
  chord tone, so a B held over C major reads as Cmaj7.
- An unwanted chord tone that the melody repeats reads as melody.

In `progression`, a plain numeral is a triad and a numeral with `7` or `maj7` is
the scale's seventh chord: `["ii7", "V7", "Imaj7", "vi7"]` in C major is Dm7,
G7, Cmaj7, Am7. A suffix the scale doesn't give, such as `I7` in major, is an
error, and half-diminished sevenths (`vii` in major, `ii` in minor) aren't
supported.

### Overriding the System Prompt

Pass `prompt_override` to replace Core's default loop system prompt for every
task in the run. Everything else, including the user prompt and checks, stays
the same, so runs that differ only by this value are directly comparable.

```python
from pathlib import Path

results = evaluator.evaluate(
    cases=[quarter_notes],
    roots=["C"],
    models=["qwen3.5:4b"],
    run_name="prompt_variant_a",
    prompt_override=Path("prompt_variant_a.txt").read_text(encoding="utf-8"),
)
```

When omitted (`None`), Core uses its default prompt. A blank string is
rejected. The exact text is saved as `prompt_override.txt` in the run
directory, and `config.json` records `prompt_override_used` and
`prompt_override_sha256` (the first 12 hex characters of the text's SHA-256)
so you can compare runs quickly and match each one to the prompt that
produced it.

### Scoring Variation Batches

Pass `batch_size` (2 to 8) to have each task ask Core for one batch of that
many alternative loops instead of a single loop. Core uses its variation
system prompt, or `prompt_override` when set. Every loop in the batch runs the
same checks and is saved as its own result.

```python
results = evaluator.evaluate(
    cases=[minor_chords],
    roots=["A"],
    models=["qwen3.5:4b"],
    run_name="variation_batch",
    batch_size=4,
)
```

- Each loop's result directory adds `-b1` through `-b<batch_size>` to the task
  ID, and `test_results.json` records `batch` as `{"index": i, "size": n}`.
- `loop.json` holds the loop's JSON as Core validated it, for checks that read
  the model's chord and note choices rather than the MIDI.
- Every batch records `batch_size` results. If Core can't save one loop, that
  loop records a `generation_error` and the saved loops are still scored. If
  the request fails or returns the wrong number of loops, every result records
  a `generation_error`. A wrong-count batch still keeps the batch messages and
  cost.
- Each loop records an equal share of the batch's `attempt_latency` and cost, so
  run totals count each batch once. Saved loops also record the whole batch's
  `api_latency`; failed ones leave it `null`.
- `config.json` records `batch_size` (`null` for single loops).

### Setting the Ollama Context Window

Pass `ollama_num_ctx` to set the context window, in tokens, that Core requests
for every Ollama model in the run. Left unset (`None`), Ollama picks the
window itself from the server's settings, the model and the GPU; it was 4096
tokens on a 12 GB GPU. A variation
batch's system prompt and loops share that window, so a batch of 4 often runs
out of it, and the batch then fails as a `generation_error`.

```python
results = evaluator.evaluate(
    cases=[minor_chords],
    roots=["A"],
    models="ollama",
    run_name="variation_batch",
    batch_size=8,
    ollama_num_ctx=16384,
)
```

16384 fits a batch of 8 with room for a model that indents its JSON. On a
12 GB GPU, qwen3.5:4b, gemma4:e4b and nemotron-3.5-bolt:e4b stay fully on the
GPU at that size. A larger window uses more VRAM, and once a model no longer
fits, Ollama runs part of it on the CPU, which is much slower. Cloud models
ignore the setting. `config.json` records `ollama_num_ctx` (`null` when unset),
because the window can change which batches complete.

## Output Structure

Each evaluation run creates a timestamped, unique directory beneath Eval's data
directory (shown here with the default suite root):

```
~/.conductor/eval/evaluations/
└── 20260210_224954_123456_my_first_eval-<hash>_<uuid16>/
    ├── run.log                    # Eval-owned lifecycle and error log
    ├── config.json                # Full evaluation configuration
    ├── prompt_override.txt        # Only when prompt_override is set
    ├── summary.json               # Aggregated results + statistics
    ├── core_artifacts/            # Core-owned MIDI, messages, and metadata
    ├── analysis/                  # Created by dashboard export
    │   └── dashboard.html
    └── results/
        └── task-an_arpeggiator_using-<fingerprint>-1/
            ├── loop.mid           # Generated MIDI file
            ├── messages.json      # Chat history (for fine-tuning)
            ├── loop.json          # With batch_size, or when Core couldn't save the loop
            └── test_results.json  # Individual test results and task metadata
```

When using `test_reasoning`, each variation receives its own task directory;
the variation is recorded in `test_results.json` rather than a subfolder:

```
# With test_reasoning=True
results/
├── task-an_arpeggiator_using-<fingerprint-none>-1/    # variation: none
├── task-an_arpeggiator_using-<fingerprint-low>-1/     # variation: low
├── task-an_arpeggiator_using-<fingerprint-medium>-1/  # variation: medium
├── task-an_arpeggiator_using-<fingerprint-high>-1/    # variation: high
└── task-an_arpeggiator_using-<fingerprint-xhigh>-1/   # variation: xhigh
```

### Core Artifacts
The evaluator intentionally retains `core_artifacts/` after copying MIDI and
messages into the report-oriented `results/` tree. Core owns generation
persistence, and retaining its canonical artifacts preserves provenance and
provider metadata for debugging. Eval does not selectively delete those files;
remove an entire completed run externally when its artifacts are no longer
needed.

When a provider returns a valid loop that Core can't convert or save, the result
records a `generation_error` with no `loop.mid`. Its `messages.json`, `loop.json`
and cost are kept, so the paid response isn't lost.

### Directory Naming
Run directories include microseconds, a hash-backed 32-character run-name
component, and a 16-character UUID suffix. Each result is stored directly
beneath `results/` in a directory named:

```
task-<32-character sanitized prompt>-<16-character fingerprint>-<occurrence>
```

The fingerprint includes case identity and resolved check parameters and the occurrence always starts at
`1`, so repeated tasks remain distinct. A run or task directory collision
fails instead of overwriting artifacts. Result JSON metadata is authoritative;
the analysis loader does not infer meaning from directory names. 

### Logging
Each run owns
one non-propagating `run.log`, which records run start and completion plus
contextual task and run failures. Eval does not capture prompts, provider
payloads, or host/root logger output.

### Saved format

The dashboard requires `"schema_version": 1` in the run's `config.json`
and every `test_results.json` file.

### Example JSON excerpts

#### config.json

Stores the full configuration used for the run:

```json
{
    "run_name": "my_first_eval",
    "timestamp": "20260207_143022_123456",
    "run_id": "20260207_143022_123456_my_first_eval-<hash>_<uuid16>",
    "schema_version": 1,
    "core_version": "0.27.0",
    "core_commit": "8c6ae0427f52c5accb4db1218e35d436efd78706",
    "cases": [{
        "name": "Quarter notes",
        "prompt": "an arpeggiator using only quarter notes",
        "scales": ["major", "minor"],
        "test_params": {"duration": {"duration": "quarter"}}
    }],
    "roots": ["C", "G"],
    "models": [["OpenAI", "gpt-5"]],
    "test_reasoning": false,
    "temperature": 0.0,
    "batch_size": null,
    "ollama_num_ctx": null,
    "prompt_override_used": false,
    "prompt_override_sha256": null
}
```

`core_version` and `core_commit` identify the installed `conductor-core` that
produced the run. Different Core code can change scores even when every other
setting matches. `core_commit` is `null` when the install has no commit
information, such as a local editable install, or when Python imports Core from
somewhere else, such as a copy on `PYTHONPATH`. Core's exact code is then
unknown, so don't use that run as a baseline.

#### summary.json

Aggregated statistics for the entire run, plus a `config` copy of
`config.json` (omitted here):

```json
{
    "run_id": "20260207_143022_123456_my_first_eval-<hash>_<uuid16>",
    "totals": {
        "total_generations": 48,
        "successful_generations": 45,
        "failed_generations": 3,
        "generation_error_generations": 2,
        "rate_limited_generations": 1,
        "check_error_generations": 0,
        "validation_failed_generations": 6,
        "ineligible_generations": 3,
        "eligible_generations": 42,
        "overall_pass_count": 36,
        "overall_pass_rate": 0.857,
        "total_cost": 1.25,
        "total_time": 120.5
    },
    "by_model": {
        "gpt-5": {
            "provider": "OpenAI",
            "tested": 24,
            "passed": 20,
            "pass_rate": 0.833,
            "total_cost": 0.50,
            "avg_latency": 2.1
        }
    },
    "by_root": { "C": { "tested": 24, "passed": 18, "pass_rate": 0.75 } },
    "by_scale": { "major": { "tested": 24, "passed": 20, "pass_rate": 0.833 } }
}
```

#### test_results.json

Each loop records the original prompt, case name and resolved expectations.
Eval fills omitted optional check parameters from the check function defaults.
The task's root and scale are stored alongside `test_params`.

```json
{
    "schema_version": 1,
    "case_name": "Quarter notes",
    "test_params": {
        "duration": {"duration": "quarter"}
    },
    "task_id": "task-an_arpeggiator_using-<fingerprint>-1",
    "model": "gpt-5",
    "provider": "OpenAI",
    "prompt": "an arpeggiator using only quarter notes in C major",
    "original_prompt": "an arpeggiator using only quarter notes",
    "root": "C",
    "scale": "major",
    "config": {
        "use_thinking": false,
        "effort": null,
        "temperature": 0.0,
        "variation_name": "standard"
    },
    "metrics": {
        "api_latency": 2.34,
        "cost": 0.0025
    },
    "tests": {
        "scale": {
            "ran": true,
            "params": { "root": "C", "scale": "major" },
            "total": 16,
            "correct": 16,
            "incorrect": 0,
            "eligible": true,
            "status": "passed",
            "pitches": { "correct": [0, 2, 4, 5, 7, 9, 11], "incorrect": [] }
        },
        "duration": {
            "ran": true,
            "params": { "duration": "quarter" },
            "total": 16,
            "correct": 16,
            "incorrect": 0,
            "lengths": {}
        },
        "overall_pass": true,
        "overall_status": "passed"
    }
}
```

`prompt` is a readable label for the case, not the model's input. The model's message is saved in `messages.json`.

### Overall Pass

Score each returned loop separately. A pass requires every selected check
to be eligible and pass. A deterministic failure counts as a failure even
if another check lacks evidence. Otherwise incomplete evidence, such as a
check with no examined notes, makes the loop ineligible. Eval records
generation errors and checker exceptions separately.

The strict pass rate is `passed / (passed + failed)`. For example, two
passes, one failure and one ineligible loop give 2/3. See
[Chord Analysis](analysis.md#chord-analysis) for position-level scoring.
