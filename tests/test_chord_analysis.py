"""Saved loop fixtures for the chord tab and full-run reports."""

import pandas as pd

from conductor_eval.chord_analysis import build_chord_figures, chord_mask


def bar(position, numeral, missing=(), extra=()):
    return {
        "bar": position,
        "numeral": numeral,
        "passed": not missing and not extra,
        "missing_pitch_classes": missing,
        "extra_pitch_classes": extra,
    }


def loop(status, bars=(), *, case="Short", scale="major", model="m", **checks):
    if bars:
        checks["chord_progression"] = {"eligible": True, "bars": bars}
    return {
        "model": model,
        "scale": scale,
        "case_name": case,
        "overall_status": status,
        "overall_eligible": status in ("passed", "failed"),
        "overall_pass": status == "passed",
        "selected_tests": list(checks),
        "check_results": checks,
    }


def counts(fig):
    trace = fig.data[0]
    return dict(zip(trace.y, map(tuple, trace.customdata), strict=True))


def test_independent_position_weights_and_overlapping_failure_counts():
    failed = {"eligible": True, "passed": False}
    frames = pd.DataFrame(
        [
            loop(
                "failed",
                [bar(1, "I", [0, 4], [1]), bar(2, "V7", [7])],
                case="Long",
                polyphony=failed,
                chord_roll=failed,
                chord_release={"eligible": False, "status": "ineligible"},
            ),
            loop("passed", [bar(1, "i")]),
            loop(
                "check_error",
                [bar(1, "I")],
                scale="minor",
                chord_roll={"status": "check_error"},
            ),
            loop("generation_error", chord_progression={}),
        ]
    )
    figures = build_chord_figures(frames)
    assert counts(figures["chord_strict_pass_rate"]) == {"m": (1, 2)}
    assert counts(figures["chord_accuracy"]) == {"m": (2, 4)}
    assert counts(figures["chord_by_position"]) == {"1": (2, 3), "2": (0, 1)}
    assert counts(figures["chord_by_numeral"]) == {
        "I major triad": (1, 2),
        "I minor triad": (1, 1),
        "V dominant seventh": (0, 1),
    }
    assert "I, i" in figures["chord_by_numeral"].data[0].text[0]
    assert counts(figures["chord_accuracy_by_case"]) == {
        "Long": (0, 2),
        "Short": (2, 2),
    }
    assert counts(figures["chord_tones"]) == {"extra": (1, 4), "missing": (2, 4)}
    assert figures["chord_tones"].data[0].text[1].startswith("3 tones")
    assert counts(figures["chord_failures"]) == dict.fromkeys(
        [
            "Generation error",
            "Check error",
            "Ineligible",
            "Missing tones",
            "Extra tones",
            "Both missing and extra",
            "Roll",
            "Polyphony",
        ],
        (1, 4),
    )


def test_non_progression_cases_and_empty_states():
    failed = {"eligible": True, "passed": False}
    plain = loop("failed", polyphony=failed)
    assert build_chord_figures(pd.DataFrame()) == {}
    assert build_chord_figures(pd.DataFrame([plain])) == {}
    df = pd.DataFrame(
        [
            plain,
            *[
                loop("failed", **{key: failed})
                for key in (
                    "harmonic_rhythm",
                    "chord_event_positions",
                    "chord_spans",
                    "chord_release",
                    "chord_roll",
                )
            ],
            loop(
                "ineligible",
                chord_progression={"eligible": False, "bars": [bar(1, "I")]},
            ),
        ]
    )
    assert chord_mask(df).tolist() == [False, True, True, True, True, True, True]
    figures = build_chord_figures(df)
    assert counts(figures["chord_strict_pass_rate"]) == {"m": (0, 5)}
    assert not figures["chord_accuracy"].data
    assert "chord_tones" not in figures
    assert counts(figures["chord_failures"]) == dict.fromkeys(
        ["Timing", "Event position", "Span", "Release", "Roll", "Ineligible"], (1, 6)
    )


def test_model_order_and_tolerated_extras():
    rows = [
        loop("passed", [bar(1, "Imaj7")], model=f"m ({level})")
        for level in ("high", "low")
    ]
    check = rows[1]["check_results"]["chord_progression"]
    check["strict"] = False
    check["bars"][0]["extra_pitch_classes"] = [1, 5]
    figures = build_chord_figures(pd.DataFrame(rows))
    assert [trace.name for trace in figures["chord_accuracy"].data] == [
        "m (low)",
        "m (high)",
    ]
    assert counts(figures["chord_tones"])["extra"] == (1, 1)
    assert not figures["chord_failures"].data
