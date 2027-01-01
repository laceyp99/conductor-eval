"""Compare current cloud models at every reasoning setting. This costs money.

Edit the models, cases and roots below for each comparison you want to run. Set
the API key for every provider you name, then run from the repo root with
``uv run --locked --all-extras python scripts/cloud_eval.py``.

As written, it makes about 1,000 paid requests, because every model runs once per
reasoning setting for each case, scale and root. It asks for confirmation first.
"""

from conductor_eval import EvaluationCase, Evaluator, confirm_direct_evaluation


def main() -> None:
    if not confirm_direct_evaluation():
        raise SystemExit(1)

    Evaluator(temperature=0.0).evaluate(
        cases=[
            EvaluationCase(
                name=f"{duration} arp",
                prompt=f"An arpeggiator in only {duration} notes",
                test_params={"duration": {"duration": duration}},
            )
            for duration in ("quarter", "eighth", "sixteenth")
        ],
        roots=["C", "A", "F#", "Eb"],
        # Names must match Core's model catalog. An outdated name stops the run
        # with an error before any request is sent.
        models=[
            "gpt-6.3-astra",
            "gpt-6.2-sol",
            "gpt-6-luna",
            "claude-fable-5-2",
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "gemini-4-neon",
            "gemini-3.8-flash",
            "gemini-3.1-flash-lite",
        ],
        run_name="cloud_models",
        test_reasoning=True,
    )


if __name__ == "__main__":
    main()
