# Changelog

## Unreleased

- **Breaking API change.** Pass named `EvaluationCase` objects to
  `Evaluator.evaluate(cases=...)`. Each case specifies its prompt, checks
  and optional scales. Eval no longer accepts shared prompts, tests or
  parameters, or infers duration from the prompt.
- **Breaking behavior change.** An unknown name in a `models` list raises a
  `ValueError` before any request is sent. Eval used to skip it silently, so a
  misspelled model could go missing from the results. A single `models` string
  already raised an error.
- **More paid requests in `models="all"`.** It now includes the OpenRouter models
  in Core's catalog. Use `models="openrouter"` for only those, or name one in
  full, such as `qwen/qwen4-max`. They need `OPENROUTER_API_KEY`.
- **Breaking behavior change.** The paid cloud comparison moved from
  `python -m conductor_eval.evaluator` to `scripts/cloud_eval.py`. It still asks
  for confirmation. It now compares current models, makes more paid requests and
  saves to Eval's data directory instead of `runs/`.
- **Breaking saved format.** Run configurations and individual results
  require `schema_version` 1. Existing files remain untouched. The dashboard
  rejects older or unsupported formats.
- Score each loop against every selected check. Only passes and deterministic
  failures contribute to the strict pass rate.
- Filter by case and compare chord positions, tones and overlapping failures
  in Chord Analysis. Switch between sequence, position and numeral grids,
  and expand the per-check table for details. HTML exports cover the full run.
- Record the installed Conductor Core version and commit in each run's
  `config.json` and `summary.json`. The commit is `null` when it is unknown,
  such as for a local editable install or a Core copy on `PYTHONPATH`; don't use
  those runs as baselines.
- **Results may change.** Update Conductor Core from v0.22.0 to v0.30.2. Its
  default loop and variation prompts now cover seventh and rolled chords, and
  Claude requests enforce the output structure. The variation prompt, used with
  `batch_size`, also has new rules for diminished and bass-first chords. Claude
  Sonnet 4.6, Opus 4.6, Opus 4.5 and Haiku 4.5 no longer receive a temperature,
  so their loops vary more between runs. A Claude reply that sends nothing
  for 5 minutes now fails. Don't compare pass rates, cost or latency directly with
  runs made on the earlier version.
- `models="all"` and `models="anthropic"` now include Claude Opus 5.6 and
  Claude Sonnet 5.6, which adds paid requests to those runs.
- Exit with a message when the dashboard asks for a run and input is closed, as in
  a script or CI job. It used to repeat the question forever.
- Keep the messages, cost and `loop.json` of a loop that Core generates but
  can't save. In a variation batch, still score the loops that were saved.
- Try four local block-triad tasks with `scripts/chord_progression_eval.py`.

### Before this changelog (July to December 2026)

Eval has no tagged releases yet. These are the changes users could notice from
the first commit up to the entries above, newest first. Where an entry says
results may change, don't compare scores directly with earlier runs.

**December**

- Set the Ollama context window for a run with `ollama_num_ctx`.
- Score every loop of a Core variation batch as its own result with `batch_size`.
- Add the `chord_spans`, `chord_release` and `chord_roll` checks. They grade
  chords in fixed spans, so block, rolled and re-struck chords can all pass.
- `chord_progression` accepts all seven scale degrees and the scale's seventh
  chords, such as `ii7` and `Imaj7`.
- **Results may change.** `chord_progression` finds each span's chord by the
  notes that end together. Correct rolled chords now pass, a melody over the
  chord is ignored, and a short chord fails only `chord_release`.
- Replace Core's system prompt for a run with `prompt_override`. The run saves
  the exact text and its hash.
- **Python 3.11 or newer is required.** Core dropped Python 3.10.
- **Results may change.** Update Conductor Core from v0.5.1 to v0.22.0 in steps.
  From v0.16.0 the model is told the key's scale notes, from v0.18.0 it can write
  chords as objects, and from v0.19.0 it is told the key's chords.

**September**

- Publish the documentation as an MkDocs site.
- Update Conductor Core to v0.5.1, which adds newly released models.

**August**

- Limit simultaneous requests separately for each cloud provider with
  `max_cloud_concurrency`, and record rate limits as `rate_limited` instead of
  as generation errors.
- Install and develop with uv and a lockfile. pip still works.
- **Results may change.** `duration` counts overlapping notes of the same pitch
  on different MIDI channels separately.

**July**

- **Results may change.** Every run includes the `scale` check, and a check needs
  completed notes to pass. Loops without evidence are `ineligible` and don't
  count in pass rates. Check errors are reported separately from failures.
- Reject unknown check names before a run starts.
- Give every run and result a unique directory, so nothing is overwritten.
- Keep each run's `run.log` separate, and leave prompts and provider responses
  out of it.
- Report unknown costs as unknown instead of zero, and keep the time spent on
  failed requests.
- Save runs under `~/.conductor/eval` by default. `CONDUCTOR_EVAL_HOME` and
  `CONDUCTOR_HOME` change the location.
- Add the `monophony`, `polyphony`, `chord_progression`, `harmonic_rhythm` and
  `chord_event_positions` checks.
- Add dashboard views for duration, texture and chords, and order models by
  reasoning effort.
