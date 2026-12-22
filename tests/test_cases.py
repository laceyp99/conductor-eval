from dataclasses import FrozenInstanceError

import pytest

from conductor_eval.cases import EvaluationCase, validate_cases


def test_case_keeps_explicit_checks_and_independent_arguments():
    params = {"chord_progression": {"progression": ["I", "IV"]}, "scale": {}}
    case = EvaluationCase("  Cadence ", "Quarter notes", params, [" Major "])
    params["chord_progression"]["progression"].clear()
    assert case.name == "Cadence"
    assert case.scales == ("major",)
    assert case.tests == ["scale", "chord_progression"]
    snapshot = validate_cases([case])[0]
    case.test_params["chord_progression"]["progression"].clear()
    assert snapshot.test_params["chord_progression"]["progression"] == ["I", "IV"]
    with pytest.raises(ValueError, match="progression"):
        validate_cases([case])
    with pytest.raises(FrozenInstanceError):
        case.name = "Renamed"


def test_scale_only_uses_both_modes_even_with_duration_in_prompt():
    case = EvaluationCase("Pulse", "Play quarter notes", {})
    assert case.tests == ["scale"]
    assert case.scales == ("major", "minor")


def test_preflight_accepts_check_defaults_and_required_arguments():
    span = {"beats_per_chord": 4, "chord_count": 2}
    params = {
        "duration": {"duration": "quarter"},
        "monophony": {},
        "polyphony": {},
        "chord_progression": {"progression": ["I", "V"]},
        "harmonic_rhythm": {"expected_onsets": [0, 4]},
        "chord_event_positions": {"expected_starts": [0, 4], "expected_ends": [4, 8]},
        "chord_spans": span,
        "chord_release": span,
        "chord_roll": span,
    }
    case = EvaluationCase("Checks", "Play", params)
    assert case.tests == ["scale", *params]
    assert case.test_params["chord_progression"] == {
        "progression": ["I", "V"],
        "beats_per_chord": 4,
        "strict": True,
    }
    assert case.test_params["chord_spans"]["min_voices"] == 3
    assert case.test_params["chord_roll"] == span
    assert "min_voices" not in span


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": " "},
        {"prompt": " "},
        {"scales": []},
        {"scales": "major"},
        {"scales": ["minor", "MINOR"]},
        {"scales": ["unknown"]},
        {"test_params": None},
        {"test_params": {"unknown": {}}},
        {"test_params": {"scale": None}},
        {"test_params": {"scale": {"root": "F"}}},
        {"test_params": {"duration": {}}},
        {"test_params": {"duration": {"duration": "quick"}}},
        {"test_params": {"monophony": {"min_voices": 1}}},
        {"test_params": {"polyphony": {"min_voices": True}}},
        {"test_params": {"chord_progression": {"progression": ["VIII"]}}},
        {"test_params": {"harmonic_rhythm": {"expected_onsets": [0.001]}}},
        {"test_params": {"chord_event_positions": {"expected_starts": [0]}}},
        {"test_params": {"chord_spans": {"beats_per_chord": 0, "chord_count": 1}}},
        {"test_params": {"chord_release": {"beats_per_chord": 4, "chord_count": -1}}},
        {"test_params": {"chord_roll": {}}},
    ],
)
def test_invalid_case_rejected(kwargs):
    with pytest.raises(ValueError, match=r"Case|test_params|Unknown test"):
        EvaluationCase(
            **({"name": "Case", "prompt": "Play", "test_params": {}} | kwargs)
        )


def test_progression_must_resolve_in_every_selected_scale():
    params = {"chord_progression": {"progression": ["Imaj7"]}}
    EvaluationCase("Tonic", "Play", params, ["major"])
    with pytest.raises(ValueError, match="minor"):
        EvaluationCase("Tonic", "Play", params)


def test_validate_cases_requires_unique_names_and_case_objects():
    with pytest.raises(ValueError, match="Duplicate"):
        validate_cases(
            [EvaluationCase(" A ", "Play", {}), EvaluationCase("a", "Go", {})]
        )
    with pytest.raises(ValueError, match="EvaluationCase"):
        validate_cases(["Play"])
    with pytest.raises(ValueError, match="non-empty"):
        validate_cases([])
