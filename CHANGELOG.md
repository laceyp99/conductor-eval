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
- Try four local block-triad tasks with `scripts/chord_progression_eval.py`.
