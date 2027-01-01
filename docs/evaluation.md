# Evaluation guide

This guide covers how to configure a run and read what it saves. For a first run
from scratch, start with [Getting started](getting-started.md).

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

## Configure a run

### Cases

An `EvaluationCase` is a named prompt with the checks its loops must pass. Pass
one or more to `evaluate(cases=...)`:

```python
from conductor_eval import EvaluationCase, Evaluator

evaluator = Evaluator(temperature=0.0)

quarter_notes = EvaluationCase(
    name="Quarter notes",
    prompt="an arpeggiator using only quarter notes",
    test_params={"duration": {"duration": "quarter"}},
)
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

Each case needs a nonblank name and prompt, plus explicit `test_params`. Names
must be unique, ignoring capitalization and surrounding whitespace. Eval
validates every case before it creates files or requests a loop.

Every root applies to every case. Cases run in major and minor unless they set
`scales`. Here the first case uses both scales and the second only minor, so
there are three combinations per root, or six loops for one model. Each extra
model or [reasoning setting](#testing-reasoning-settings) repeats all six.

`evaluate()` returns the contents of [`summary.json`](#summaryjson).

Core adds the key, its scale notes and its triads to your prompt. For the first
case in C major, the model receives:

```text
Key: C major
Scale notes: C, D, E, F, G, A, B
Chords: I = C major, ii = D minor, iii = E minor, IV = F major, V = G major, vi = A minor, vii = B dim

an arpeggiator using only quarter notes.
```

`messages.json` holds the message each loop was generated from.

### Model Selection

| `models` value | What runs |
|-------|-------------|
| `"all"` (the default) | Every OpenAI, Anthropic, Google and OpenRouter model in Core's catalog, plus every local Ollama model |
| `"openai"`, `"anthropic"`, `"google"`, `"openrouter"` | Every model in Core's catalog from that provider |
| `"ollama"` | Every local Ollama model |
| `["gpt-5.4", "qwen/qwen4-max"]` | Only the models you name |

Provider names and `"all"` can start many paid requests, so prefer a list.

OpenRouter models need their full name from Core's catalog, including the part
before the slash: `qwen/qwen4-max`, not `qwen4-max`. Only models in the catalog
work, not everything OpenRouter offers.

A misspelled or uninstalled model name raises a `ValueError` that lists every
unknown name, before any request is sent. Local models need Ollama running and
the full installed name, such as `llama3.2:1b`. `models="ollama"` is different:
if Ollama isn't running or has no models, the run finishes with zero generations.

### Temperature

`Evaluator(temperature=...)` applies to the whole run. Some models don't accept a
temperature, including every Claude model, and Core then leaves yours out.
`config.json` still records the value you asked for.

### Testing Reasoning Settings

Set `test_reasoning=True` to run every reasoning setting a model supports:

```python
results = evaluator.evaluate(
    cases=[minor_chords],
    roots=["C", "G"],
    models=["gpt-5.4", "claude-opus-4-5"],
    run_name="reasoning_test",
    test_reasoning=True,
)
```

What runs depends on the model's entry in Core's catalog:

| Model | `test_reasoning=True` | `test_reasoning=False` (default) |
|-------|------------|------------|
| Has effort levels (most current cloud models) | Once per level, such as `none`, `low`, `medium`, `high`, `xhigh` | The first level listed, usually the lowest |
| Can only turn thinking on or off, such as `claude-opus-4-5` | `standard` (off) and `w_reasoning` (on) | `standard` |
| No reasoning support, and all Ollama models | `standard` | `standard` |

The example above makes 14 paid requests: five effort levels plus two
thinking modes, in two roots. A default run can still use and bill reasoning
tokens, because some models' lowest level is `low` rather than `none`.

### Configuring Checks

The keys of `test_params` select the checks. Eval adds `scale` to every case.
Use `test_params={}` for scale alone, or `test_params={"polyphony": {}}`
for scale and the default two-voice minimum.

| Check | Passes when | Parameters |
|------|-------------|----------------|
| `scale` | Every note belongs to the scale | None; uses the task's root and scale |
| `duration` | Every note has the expected length | `duration`: `sixteenth`, `eighth`, `quarter`, `half` or `whole` |
| `monophony` | No notes overlap | None |
| `polyphony` | At least `min_voices` notes sound together at some moment | `min_voices` (default `2`) |
| `harmonic_rhythm` | Notes begin at every listed position and nowhere else | `expected_onsets`: beats counted from 0 |
| `chord_event_positions` | Notes use every listed start/end pair and no others | `expected_starts` and `expected_ends`: matching lists of beats |
| `chord_progression` | Each span holds the expected chord | `progression`: Roman numerals; `beats_per_chord` (default `4`); `strict` (default `True`) also fails extra chord tones |
| `chord_spans` | In every span, at least `min_voices` of the notes starting there sound together | `beats_per_chord`, `chord_count`, `min_voices` (default `3`) |
| `chord_release` | Every span's chord ends when the span ends | `beats_per_chord`, `chord_count` |
| `chord_roll` | Every span's chord begins at two or more different times | `beats_per_chord`, `chord_count` |

### Grading Chord Progressions

`harmonic_rhythm` and `chord_event_positions` grade exact note positions, so
they suit prompts like "block chords on every beat".

`chord_progression` and the span checks (`chord_spans`, `chord_release`,
`chord_roll`) instead split the loop into spans of `beats_per_chord` beats, so
block, rolled, and re-struck chords can all be graded. Give each span check the
same values, such as `{"beats_per_chord": 4, "chord_count": 4}` for one chord per
bar, and leave out `chord_release` for re-struck or rhythmic chords. The span
checks fail if a note starts after the last span; `chord_progression` ignores
those notes.

A note belongs to the span it starts in. A chord held over from an earlier span
leaves the later span empty, and a chord that starts early, even a sixteenth
before the bar line, counts toward the earlier span. Both fail, so the checks
grade the chord rhythm the prompt asked for.

**Chords and melody.** Core writes both to one MIDI track, so
`chord_progression`, `chord_release`, and `chord_roll` find each span's chord by
its shape: the largest group of notes that end together. If two or more of them
start together first, they are a block chord and later notes are melody;
otherwise the chord is rolled and the whole group counts. Melody is not graded
as part of the chord. Two cases stay ambiguous:

- A melody note held from the chord's first tick to its release counts as a
  chord tone, so a B held over C major reads as Cmaj7.
- An unwanted chord tone that the melody repeats reads as melody.

**Numerals.** `progression` works in major and minor and accepts `I` to `VII`.
Case is ignored: chord quality comes from the scale, so `V` in a minor key is a
minor chord. A plain numeral is a triad, and `7` or `maj7` names the scale's
seventh chord: `["ii7", "V7", "Imaj7", "vi7"]` in C major is Dm7, G7, Cmaj7, Am7.
A suffix the scale doesn't give, such as `I7` in major, is an error.
Half-diminished sevenths (`vii` in major, `ii` in minor) aren't supported.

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

A blank string is rejected. The run saves the exact text as
`prompt_override.txt`, and `config.json` records the first 12 hex characters of
its SHA-256 as `prompt_override_sha256`, so you can match each run to its prompt.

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

- Result directories end in `-b1` through `-b<batch_size>`. `test_results.json`
  records `batch` as `{"index": i, "size": n}`, where `index` counts from 0.
- `loop.json` holds the loop's JSON as Core validated it, for checks that read
  the model's chord and note choices rather than the MIDI.
- Every batch records `batch_size` results. If Core can't save one loop, that
  loop records a `generation_error` and the saved loops are still scored. If
  the request fails or returns the wrong number of loops, every result fails. A
  wrong-count batch still keeps its messages and cost, and any loops Core saved
  stay in `core_artifacts/`.
- Each loop records an equal share of the batch's `attempt_latency` and cost, so
  run totals count each batch once. Saved loops also record the whole batch's
  `api_latency`, which is what average latency uses; failed ones leave it `null`.

### Setting the Ollama Context Window

Pass `ollama_num_ctx` to set the context window, in tokens, for every Ollama
model in the run. Cloud models ignore it. When unset, Ollama picks the window
from the server's settings, the model and the GPU; it was 4096 tokens on a 12 GB
GPU. A variation batch's prompts and loops share that window. If they fill it,
the whole batch fails as a `generation_error`. Loops with more notes need more
tokens.

```python
results = evaluator.evaluate(
    cases=[minor_chords],
    roots=["A"],
    models=["qwen3.5:4b"],
    run_name="variation_batch",
    batch_size=8,
    ollama_num_ctx=16384,
)
```

As a starting point, qwen3.5:4b, gemma4:e4b and nemotron-3.5-bolt:e4b behaved
this way on a 12 GB GPU in December 2026, with reasoning off:

| Batch and window | Sustained triads | Sixteenth-note arpeggio |
| --- | --- | --- |
| 4 loops at 4096 | Fit | Ran out |
| 8 loops at 16384 | Fit | Fit |

Reasoning uses the same window, so allow more room for it. A larger window
doesn't make a model return the right number of loops.

A larger window also needs more GPU memory. While the model is loaded, run
`ollama ps` and check that `PROCESSOR` says `100% GPU`. Otherwise Ollama is
running part of the model on the CPU, which is much slower. Compare runs only at
the same setting, because the window can change which batches complete.

## While a run is in progress

Cloud models run first, then Ollama models one at a time, grouped by model so
the GPU loads each once. A live table shows pass rate and latency per model,
plus cost for cloud models.

**Concurrency.** Eval sends up to four requests at once to each cloud provider.
Change this with `evaluate(max_cloud_concurrency=...)`. It limits simultaneous
requests, not requests or tokens per minute, so lower it or split the run if a
provider rate limits you.

**Failures.** A failed request or a check that raises an error doesn't stop the
run. The loop records its status and the run continues.

**Interruptions.** A stopped run keeps the results saved so far but has no
`summary.json`, and it can't be resumed.

**Notebooks.** Cloud models can't run from a Jupyter cell, because Eval starts
its own event loop. Use a script instead.

## Output Structure

Each run creates a new directory in Eval's
[data directory](getting-started.md#data-directory):

```
~/.conductor/eval/evaluations/
└── 20260210_224954_123456_my_first_eval-<hash>_<id>/
    ├── run.log                    # Run start, completion, and failures
    ├── config.json                # Full evaluation configuration
    ├── prompt_override.txt        # Only when prompt_override is set
    ├── summary.json               # Aggregated results
    ├── core_artifacts/            # Core's own MIDI, messages, and metadata
    ├── analysis/                  # Created by dashboard export
    └── results/
        └── task-an_arpeggiator_usin-<hash>-<fingerprint>-1/
            ├── loop.mid           # Generated MIDI file
            ├── messages.json      # Chat history (for fine-tuning)
            ├── loop.json          # With batch_size, or when Core couldn't save the loop
            └── test_results.json  # Check results and task metadata
```

Directory names are unique, and Eval never overwrites an existing one. Read the
model, reasoning setting and other details from the JSON files, not from the
names.

When a provider returns a valid loop that Core can't convert or save, the result
records a `generation_error` with no `loop.mid`. Its `messages.json`, `loop.json`
and cost are kept, so the paid response isn't lost.

`core_artifacts/` repeats the MIDI and messages on purpose. It is Core's original
record, with provider metadata that helps when debugging.

`run.log` gives each failure's error type and code location, but not its message,
prompts or provider responses. Read the message from `error` in
`test_results.json`.

The examples below are shortened. Real files contain more fields.

### config.json

```json
{
    "run_name": "my_first_eval",
    "timestamp": "20260207_143022_123456",
    "run_id": "20260207_143022_123456_my_first_eval-<hash>_<id>",
    "schema_version": 1,
    "core_version": "0.30.2",
    "core_commit": "851db51408f9413c304a8b6d038836cbfbbdf772",
    "cases": [{
        "name": "Quarter notes",
        "prompt": "an arpeggiator using only quarter notes",
        "scales": ["major", "minor"],
        "test_params": {"duration": {"duration": "quarter"}}
    }],
    "roots": ["C", "G"],
    "models": [["OpenAI", "gpt-5.4"]],
    "test_reasoning": false,
    "temperature": 0.0,
    "max_cloud_concurrency": 4,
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

### summary.json

Totals for the run, plus a `config` copy of `config.json` (omitted here):

```json
{
    "run_id": "20260207_143022_123456_my_first_eval-<hash>_<id>",
    "totals": {
        "total_generations": 4,
        "successful_generations": 3,
        "failed_generations": 1,
        "generation_error_generations": 0,
        "rate_limited_generations": 1,
        "check_error_generations": 0,
        "validation_failed_generations": 1,
        "ineligible_generations": 0,
        "eligible_generations": 3,
        "overall_pass_count": 2,
        "overall_pass_rate": 0.667,
        "total_cost": 0.0075,
        "total_time": 9.4
    },
    "by_model": {
        "gpt-5.4": {
            "provider": "OpenAI",
            "tested": 4,
            "passed": 2,
            "failed": 1,
            "validation_failed": 1,
            "eligible": 3,
            "pass_rate": 0.667,
            "total_cost": 0.0075,
            "avg_latency": 2.34
        }
    },
    "by_root": { "C": { "tested": 2, "passed": 1, "eligible": 2, "pass_rate": 0.5 } },
    "by_scale": { "major": { "tested": 2, "passed": 2, "eligible": 2, "pass_rate": 1.0 } }
}
```

`failed_generations`, and `failed` under `by_model`, count requests that returned
no usable loop, including rate limits. Loops that were generated but failed a
check are counted under `validation_failed`.

### test_results.json

```json
{
    "schema_version": 1,
    "case_name": "Quarter notes",
    "test_params": {
        "duration": {"duration": "quarter"}
    },
    "task_id": "task-an_arpeggiator_usin-<hash>-<fingerprint>-1",
    "model": "gpt-5.4",
    "provider": "OpenAI",
    "prompt": "an arpeggiator using only quarter notes in C major",
    "original_prompt": "an arpeggiator using only quarter notes",
    "root": "C",
    "scale": "major",
    "config": {
        "use_thinking": true,
        "effort": "none",
        "temperature": 0.0,
        "variation_name": "none"
    },
    "metrics": {
        "api_latency": 2.34,
        "attempt_latency": 2.34,
        "cost": 0.0025,
        "cost_available": true
    },
    "tests": {
        "scale": {
            "ran": true,
            "params": { "root": "C", "scale": "major" },
            "total": 16,
            "correct": 16,
            "incorrect": 0,
            "eligible": true,
            "passed": true,
            "status": "passed",
            "pitches": { "correct": [0, 2, 4, 5, 7, 9, 11], "incorrect": [] }
        },
        "duration": {
            "ran": true,
            "params": { "duration": "quarter" },
            "total": 16,
            "correct": 16,
            "incorrect": 0,
            "eligible": true,
            "passed": true,
            "status": "passed",
            "lengths": {}
        },
        "overall_pass": true,
        "overall_status": "passed"
    },
    "error": null
}
```

- `prompt` is a readable label for the task, not the model's input. The model's
  message is saved in `messages.json`.
- `test_params` includes the default of any optional parameter you left out.
- `lengths` counts wrong note lengths, in beats: `{"0.5": 3}` is three eighth
  notes.
- When generation fails, `error` holds the message and `tests` has only
  `overall_pass` and `overall_status`.

### Overall Pass

Each loop gets one `overall_status`:

| Status | Meaning |
|---|---|
| `passed` | Every selected check passed |
| `failed` | At least one check failed |
| `ineligible` | Nothing failed, but a check had no notes to examine |
| `check_error` | A check raised an error, whatever the others found |
| `generation_error` | No loop was generated or saved |
| `rate_limited` | The provider rate limited the request |

A loop with no notes is still `failed` if its case uses `chord_progression`,
`harmonic_rhythm` or `chord_event_positions`, because those checks expect
specific notes.

The strict pass rate is `passed / (passed + failed)`; those are the *eligible*
loops. For example, two passes, one failure and one ineligible loop give 2/3. See
[Chord Analysis](analysis.md#chord-analysis) for position-level scoring.
