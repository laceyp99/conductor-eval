"""Run a small, intentional evaluation against local Ollama models.

Use this script as a starting point when experimenting with Eval settings. It
keeps the model list explicit so running it cannot silently expand into the
paid cloud-model matrix supported by :class:`conductor_eval.Evaluator`.

Before running it:
    1. Install Conductor Eval and its dependencies.
    2. Start Ollama and make sure the models below are installed.
    3. Run ``uv run --locked --all-extras python scripts/test_eval.py`` from the repo root.

Results are written beneath Eval's default
``~/.conductor/eval/evaluations/`` directory using the evaluator's timestamped
run-directory layout. ``CONDUCTOR_EVAL_HOME`` and ``CONDUCTOR_HOME`` can
override that location.
"""

from conductor_eval import EvaluationCase, Evaluator


def main() -> None:
    """Run an intentional local-model evaluation using Eval's default output."""

    # --- Evaluation-wide settings -----------------------------------------
    # A temperature of zero favors repeatable output. Provider responses can
    # still vary, so this does not make a model evaluation fully deterministic.
    evaluator = Evaluator(temperature=0.0)

    # One case x two default scales x two roots x two models = eight tasks.
    evaluator.evaluate(
        cases=[
            EvaluationCase(
                name="Quarter notes",
                prompt="an arpeggiator using only quarter notes",
                test_params={"duration": {"duration": "quarter"}},
            )
        ],
        roots=["C", "G"],
        # Explicit local model names prevent an accidental broad or paid run.
        # Replace these values with model names installed in your Ollama setup.
        models=["llama3.2:1b", "granite4.1:3b"],
        # The run name becomes part of evaluations/<timestamp>_<run_name>/
        # beneath Eval's resolved data directory.
        run_name="test_eval",
    )


if __name__ == "__main__":
    # This guard keeps importing the script from immediately starting a run.
    main()
