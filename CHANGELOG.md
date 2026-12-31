# Changelog

## Unreleased

- **Breaking API change.** Pass named `EvaluationCase` objects to
  `Evaluator.evaluate(cases=...)`. Each case specifies its prompt, checks
  and optional scales. Eval no longer accepts shared prompts, tests or
  parameters, or infers duration from the prompt.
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
- **Results may change.** Update Conductor Core from v0.22.0 to v0.27.0. Its
  default loop and variation prompts now cover seventh and rolled chords, and
  Claude requests enforce the output structure. Don't compare pass rates,
  cost or latency directly with runs made on the earlier version.
- `models="all"` and `models="anthropic"` now include Claude Opus 5.6 and
  Claude Sonnet 5.6, which adds paid requests to those runs.
- Exit with a message when the dashboard asks for a run and input is closed, as in
  a script or CI job. It used to repeat the question forever.
- Keep the messages, cost and `loop.json` of a loop that Core generates but
  can't save. In a variation batch, still score the loops that were saved.
- Try four local block-triad tasks with `scripts/chord_progression_eval.py`.
