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
        checks["chord_progression"] = {
            "eligible": True,
            "bars": bars,
            "passed": all(b["passed"] for b in bars),
        }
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
    summary = figures["chord_summary"].data[0].cells.values
    assert [column[0] for column in summary] == [
        "m",
        "1/2  (50.0%)",
        "2/4  (50.0%)",
        "3 in 2/4",
        "1 in 1/4",
    ]
    sequence, position, numeral = figures["chord_progression"].data
    assert "Short" in sequence.y[1]
    assert sequence.z[1][1] is None
    assert position.text[0] == ["2/3", "0/1"]
    assert dict(zip(numeral.x, numeral.text[0], strict=True)) == {
        "I major triad": "1/2",
        "I minor triad": "1/1",
        "V dominant seventh": "0/1",
    }
    assert "I, i" in numeral.customdata[0][0]
    strict, accuracy = figures["chord_cases"].data
    assert strict.text[0] == ["0/1", "1/1"]
    assert accuracy.text[0] == ["0/2", "2/2"]
    missing, extra = figures["chord_tones"].data
    assert missing.x[0] == -3
    assert extra.x[0] == 1
    details = figures["chord_diagnostics"].data[0].cells.values
    assert {
        k: v for k, v in zip(details[1], details[3], strict=True) if v
    } == dict.fromkeys(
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
        "1/4  (25.0%)",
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
                loop("failed", case=key, **{key: failed})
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
    summary = figures["chord_summary"].data[0].cells.values
    assert summary[1][0] == "0/5  (0.0%)"
    assert summary[2][0] == "N/A"
    assert "chord_progression" not in figures
    assert "chord_tones" not in figures
    assert "Strict loops" in figures["chord_cases"].layout.title.text
    details = figures["chord_diagnostics"].data[0].cells.values
    assert [v for v in details[3] if v] == ["1/6  (16.7%)"] * 6


def test_model_order_and_tolerated_extras():
    rows = [
        loop("passed", [bar(1, "Imaj7")], model=f"m ({level})")
        for level in ("high", "low")
    ]
    check = rows[1]["check_results"]["chord_progression"]
    check["strict"] = False
    check["bars"][0]["extra_pitch_classes"] = [1, 5]
    figures = build_chord_figures(pd.DataFrame(rows))
    assert figures["chord_summary"].data[0].cells.values[0] == ["m (low)", "m (high)"]
    assert figures["chord_tones"].data[1].x == (2, 0)
    assert not any(figures["chord_diagnostics"].data[0].cells.values[3])


def test_sequence_hover_explains_a_wrong_chord():
    chord = bar(1, "I", [4], [5])
    chord.update(expected_pitch_classes=[0, 4, 7], actual_pitch_classes=[0, 5, 7])
    figures = build_chord_figures(pd.DataFrame([loop("failed", [chord])]))
    grid = figures["chord_progression"].data[0]
    assert "-1 +1" in grid.text[0][0]
    assert "Expected: C E G" in grid.customdata[0][0]
    assert "Actual: C F G" in grid.customdata[0][0]
    assert "chord_cases" not in figures
