"""Evaluate four block-triad progressions with one local Ollama model.

Install llama3.2:1b in Ollama, start the server, then run from the checkout
with ``uv run --locked --all-extras python scripts/chord_progression_eval.py``.
Four cases x one scale each x one root x one model = four single-loop tasks.
"""

from conductor_eval import EvaluationCase, Evaluator


def block_triads(scale: str, progression: str) -> EvaluationCase:
    """Ask for one sustained triad per four-beat bar."""
    return EvaluationCase(
        name=f"{scale.title()} {progression}",
        prompt=(
            f"Four sustained block triads following {progression}, one per bar. "
            "Start each triad on beat one and hold all three notes for four beats."
        ),
        scales=(scale,),
        test_params={
            "polyphony": {"min_voices": 3},
            "chord_progression": {
                "progression": progression.split("-"),
                "beats_per_chord": 4,
                "strict": True,
            },
            "harmonic_rhythm": {"expected_onsets": [0, 4, 8, 12]},
            "chord_event_positions": {
                "expected_starts": [0, 4, 8, 12],
                "expected_ends": [4, 8, 12, 16],
            },
        },
    )


def main() -> None:
    Evaluator(temperature=0.0).evaluate(
        cases=[
            block_triads("major", "I-V-vi-IV"),
            block_triads("major", "I-vi-IV-V"),
            block_triads("minor", "i-VI-III-VII"),
            block_triads("minor", "i-iv-v-i"),
        ],
        roots=["C"],
        models=["llama3.2:1b"],
        run_name="block_triads",
    )


if __name__ == "__main__":
    main()
