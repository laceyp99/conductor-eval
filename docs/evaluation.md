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
from conductor_eval import Evaluator

evaluator = Evaluator(temperature=0.0)

# Single prompt, multiple roots, one provider
results = evaluator.evaluate(
    prompts="an arpeggiator using only quarter notes",
    roots=["C", "G"],
    models="openai",
    run_name="quarter_note_test",
)
```

The evaluator runs both major and minor scales for every root. Core sends the model the key, the key's scale notes, and your prompt:

```text
Key: C major
Scale notes: C, D, E, F, G, A, B

an arpeggiator using only quarter notes.
```

Results label each case `"{prompt} in {root} {scale}"`. Each case's `messages.json` holds the exact message the model received.

### Multiple Prompts

Test different musical patterns in a single run:

```python
results = evaluator.evaluate(
    prompts=[
        "an arpeggiator using only quarter notes",
        "an arpeggiator using only eighth notes",
        "an arpeggiator using only sixteenth notes",
    ],
    roots=["C", "D", "E", "F", "G", "A", "B"],
    models="all",
    run_name="duration_comparison",
)
```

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

Eval uses provider metadata to organize batches and reports, but generation
requests identify only the selected model. Conductor Core resolves the actual
provider route and records that provider with its generation artifacts.

### Testing Reasoning Variations

When `test_reasoning=True`, the evaluator tests all thinking modes and effort levels for compatible models:

```python
results = evaluator.evaluate(
    prompts="complex chord progression",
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

The `tests` parameter controls which validation tests run on generated MIDI:

```python
results = evaluator.evaluate(
    prompts="an arpeggiator using only quarter notes",
    roots=["C"],
    models="openai",
    run_name="scale_only_test",
    tests=["scale"],  # Only run scale test, skip duration
)
```

| Test | Description | Auto-Detection |
|------|-------------|----------------|
| `scale` | Validates notes belong to the specified scale | Always uses root/scale from prompt |
| `duration` | Validates note durations match expected value | Detects from keywords: `quarter`, `eighth`, `sixteenth`, `16th`, `8th`, `half`, `whole` |
| `monophony` | Validates that completed notes never overlap | None; no parameters required |
| `polyphony` | Validates that the MIDI reaches a minimum number of simultaneous voices | None; set `min_voices` in `test_params` (default: `2`) |
| `chord_progression` | Validates the diatonic chord in each fixed harmonic span, read from the notes that start in it. Block and rolled chords pass and a melody over the chord is ignored; a chord held over from an earlier span or entering early fails; chord length is left to `chord_release` | None; set `progression` (Roman numerals `I` to `VII`; case is ignored and chord quality comes from the scale, so `v` in a minor key is a minor chord; add `7` or `maj7` for the scale's seventh chords, such as `ii7` or `Imaj7`) and optional `beats_per_chord`/`strict` in `test_params`; root and scale are supplied automatically |
| `harmonic_rhythm` | Validates that completed notes begin only at the expected beat positions | None; set `expected_onsets` in `test_params` |
| `chord_event_positions` | Validates that every completed note uses an expected start/end beat pair | None; set `expected_starts` and `expected_ends` in `test_params` |
| `chord_spans` | Validates that every chord span holds a chord: at least `min_voices` of the notes starting in the span sound together at some moment | None; set `beats_per_chord`, `chord_count`, and optional `min_voices` (default: `3`) in `test_params` |
| `chord_release` | Validates that the chord in every span ends when the span ends; a melody over it is ignored | None; set `beats_per_chord` and `chord_count` in `test_params` |
| `chord_roll` | Validates that every chord span is staggered: the span's chord begins at two or more different times, and a melody over a block chord doesn't count | None; set `beats_per_chord` and `chord_count` in `test_params` |

The `scale` test always runs since root and scale are always applied to prompts. Duration keywords are owned by `conductor_core.music` as `DURATION_KEYWORDS` and shared with the evaluator. Parameters for the other tests are passed through `test_params`, keyed by test name.

### Grading Chord Progressions

`harmonic_rhythm` and `chord_event_positions` grade exact note start
positions, so only block chords on the expected grid pass. Use them when the
prompt asks for that, for example "block chords on every beat".

`chord_spans`, `chord_release`, and `chord_roll` grade when the chord changes
instead. The loop is split into `chord_count` spans of `beats_per_chord`
beats, and each note belongs to the span it starts in. A note held over from an
earlier span never counts toward a later one.

- `chord_spans` passes when, in every span, at least `min_voices` of that
  span's notes sound together at some moment. Block, rolled, and re-struck
  chords all pass; an empty span or a broken chord that never stacks fails.
- `chord_release` passes when every span's chord ends exactly at the end of its
  span. Rolled tones may enter late but release together at the chord change.
  If a span has no chord of three or more notes, or strikes more than one,
  every note in it must end with the span.
- `chord_roll` passes when, in every span, the span's chord begins at two or
  more different times. A block chord fails, even with a melody over it or
  struck twice. It doesn't grade the spacing between entries. Use it only when
  the prompt asks for staggered entries.

Core places notes on a sixteenth-note grid, so the smallest stagger it can
write is one sixteenth (125 ms at 120 BPM). A player's roll is usually much
faster than that, so a prompt that only says "rolled" can fairly be answered
with block chords. Ask for the stagger in grid terms when grading it:

```python
spans = {"beats_per_chord": 4, "chord_count": 4}
results = evaluator.evaluate(
    prompts=(
        "a chord progression, one chord per bar, "
        "each chord tone entering one sixteenth note after the last"
    ),
    roots=["C"],
    models=["qwen3.5:4b"],
    run_name="staggered_chords",
    tests=["chord_spans", "chord_release", "chord_roll"],
    test_params={"chord_spans": spans, "chord_release": spans, "chord_roll": spans},
)
```

For re-struck or rhythmic chords, use `chord_spans` without `chord_release`.
None of these checks reads which chord was played; use `chord_progression`
for that. It uses the same spans: only notes that start in a span count, so a
chord written once and held for two spans fails the second one. A chord pushed
in early, such as one that starts a sixteenth before the bar line, lands in the
earlier span, so both spans fail.

A plain numeral in `progression` is a triad, so a played seventh fails it. A
numeral with a suffix is the scale's seventh chord, so a plain triad fails it:
`["ii7", "V7", "Imaj7", "vi7"]` in C major is Dm7, G7, Cmaj7, Am7. A suffix the
scale doesn't give, such as `I7` in major, is an error. Half-diminished sevenths
(`vii` in major, `ii` in minor) aren't supported.

`chord_progression`, `chord_release`, and `chord_roll` allow a melody over the
chord. Core writes chords and melody to one MIDI track, so the checks find the chord by its
shape: the largest group of notes in the span that end together. If two or more
of those start together first, they are the chord and later notes are melody;
otherwise the chord is rolled and the whole group counts. When the melody
repeats a chord tone's pitch, MIDI cuts the chord tone short, and the checks
still count it as played and held. Two cases stay ambiguous in MIDI:

- A melody note held from the chord's first tick to its release counts as a
  chord tone, so a B held over C major reads as Cmaj7.
- An unwanted chord tone that the melody repeats reads as melody.

### Overriding the System Prompt

Pass `prompt_override` to replace Core's default loop system prompt for every
task in the run. Everything else, including the user prompt and checks, stays
the same, so runs that differ only by this value are directly comparable.

```python
from pathlib import Path

results = evaluator.evaluate(
    prompts="an arpeggiator using only quarter notes",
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

### Directory Naming
Run directories include microseconds, a hash-backed 32-character run-name
component, and a 16-character UUID suffix. Each result is stored directly
beneath `results/` in a directory named:

```
task-<32-character sanitized prompt>-<16-character fingerprint>-<occurrence>
```

The fingerprint covers all task inputs and the occurrence always starts at
`1`, so repeated tasks remain distinct. A run or task directory collision
fails instead of overwriting artifacts. Result JSON metadata is authoritative;
the analysis loader does not infer meaning from directory names. 

### Logging
Each run owns
one non-propagating `run.log`, which records run start and completion plus
contextual task and run failures. Eval does not capture prompts, provider
payloads, or host/root logger output.

### Example JSON Schemas
#### config.json

Stores the full configuration used for the run:

```json
{
    "run_name": "my_first_eval",
    "timestamp": "20260207_143022_123456",
    "run_id": "20260207_143022_123456_my_first_eval-<hash>_<uuid16>",
    "prompts": ["an arpeggiator using only quarter notes"],
    "roots": ["C", "G"],
    "scales": ["major", "minor"],
    "models": [["OpenAI", "gpt-5"]],
    "tests": ["scale", "duration"],
    "test_reasoning": false,
    "temperature": 0.0,
    "prompt_override_used": false,
    "prompt_override_sha256": null
}
```

#### summary.json

Aggregated statistics for the entire run:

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

Individual results for each generation:

```json
{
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
            "detected_from_prompt": true,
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

Overall pass rates use only eligible results as their denominator. Each result persists
an `overall_status` of `passed`, `failed`, `ineligible`, `generation_error`,
`rate_limited`, or `check_error`. 

A check with no examined notes is ineligible and can never make `overall_pass` true. A checker exception is a `check_error`, is excluded from pass-rate
denominators, and is reported separately from a musical validation failure.
