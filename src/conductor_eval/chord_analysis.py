"""Chord diagnostics from saved loop results. No MIDI is re-evaluated here."""

import pandas as pd
import plotly.graph_objects as go
from conductor_core.music import SCALE_INTERVALS

from .checks import _ROMAN_DEGREES

_FAILURE_LABELS = {
    "harmonic_rhythm": "Timing",
    "chord_event_positions": "Event position",
    "chord_spans": "Span",
    "chord_release": "Release",
    "chord_roll": "Roll",
    "polyphony": "Polyphony",
    "scale": "Scale",
    "duration": "Duration",
    "monophony": "Monophony",
}
CHORD_CHECKS = {
    "chord_progression": "Chord Progression",
    "harmonic_rhythm": "Harmonic Rhythm",
    "chord_event_positions": "Event Positions",
    "chord_spans": "Chord Spans",
    "chord_release": "Chord Release",
    "chord_roll": "Chord Roll",
}


def chord_mask(df: pd.DataFrame) -> pd.Series:
    """Include failed generation attempts based on selected checks."""
    if df.empty:
        return pd.Series(False, index=df.index)
    return df["selected_tests"].map(
        lambda names: not CHORD_CHECKS.keys().isdisjoint(names)
    )


def _degree_quality(scale, numeral):
    # Resolve from the diatonic intervals, since numeral casing is not authoritative.
    degree = numeral.upper().removesuffix("MAJ7").removesuffix("7")
    index = _ROMAN_DEGREES[degree]
    scale_steps = SCALE_INTERVALS[scale.lower()]
    third, fifth, seventh = (
        (scale_steps[(index + offset) % 7] - scale_steps[index]) % 12
        for offset in (2, 4, 6)
    )
    if numeral.endswith("7"):
        quality = "major" if seventh == 11 else "dominant" if third == 4 else "minor"
        return f"{degree} {quality} seventh"
    quality = "diminished" if fifth == 6 else "minor" if third == 3 else "major"
    return f"{degree} {quality} triad"


def _observations(df):
    positions, failures = [], []
    for row in df.itertuples():
        tests = row.check_results
        status = row.overall_status
        causes = set()
        if status in ("generation_error", "rate_limited"):
            causes.add(
                "Generation error" if status == "generation_error" else "Rate limited"
            )
        else:
            for key in row.selected_tests:
                check = tests.get(key, {})
                if check.get("status") == "check_error":
                    causes.add("Check error")
                elif not check.get("eligible"):
                    causes.add("Ineligible")
                elif key == "chord_progression":
                    for bar in check["bars"]:
                        missing = len(bar["missing_pitch_classes"])
                        extra = len(bar["extra_pitch_classes"])
                        positions.append(
                            {
                                "model": row.model,
                                "case_name": row.case_name,
                                "position": bar["bar"],
                                "numeral": bar["numeral"],
                                "degree": _degree_quality(row.scale, bar["numeral"]),
                                "passed": bar["passed"],
                                "missing": missing,
                                "extra": extra,
                            }
                        )
                        if not bar["passed"]:
                            if missing:
                                causes.add("Missing tones")
                            if extra and check.get("strict", True):
                                causes.add("Extra tones")
                elif not check["passed"]:
                    causes.add(_FAILURE_LABELS[key])
        if {"Missing tones", "Extra tones"} <= causes:
            causes.add("Both missing and extra")
        failures.append({"model": row.model, **dict.fromkeys(sorted(causes), True)})
    return pd.DataFrame(positions), pd.DataFrame(failures)


def _rates(df, title, models, group="model", *, empty_message="No eligible loops"):
    """Draw one model trace per reasoning variant with explicit denominators."""
    from .analysis import (
        MODEL_COLORS,
        _empty_performance_figure,
        _rate_labels_and_counts,
        apply_plotly_theme,
    )

    if df.empty:
        return _empty_performance_figure(title, empty_message)
    fig = go.Figure()
    categories = sorted(df[group].unique()) if group != "model" else models
    for index, model in enumerate(models):
        rows = df[df["model"] == model]
        if rows.empty:
            continue
        by_group = rows.groupby(group)
        stats = by_group["passed"].agg(["sum", "size"])
        rates = stats["sum"] / stats["size"] * 100
        labels, counts = _rate_labels_and_counts(rates, stats["sum"], stats["size"])
        if group == "tone":
            labels = [
                f"{total} tones · {label}"
                for total, label in zip(by_group["total"].sum(), labels, strict=True)
            ]
        if group == "degree":
            originals = by_group["numeral"].agg(
                lambda values: ", ".join(sorted(set(values)))
            )
            labels = [
                f"{label} · {original}"
                for label, original in zip(labels, originals, strict=True)
            ]
        fig.add_bar(
            name=model,
            x=rates.tolist(),
            y=stats.index.astype(str).tolist(),
            marker_color=MODEL_COLORS[index % len(MODEL_COLORS)],
            orientation="h",
            text=labels,
            customdata=counts,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{fullData.name}<br>%{y} · %{text}<extra></extra>",
        )
    fig.update_layout(
        title=title,
        barmode="group" if group != "model" else "overlay",
        showlegend=group != "model",
        legend={"orientation": "h", "y": -0.15},
        height=max(320, 180 + 32 * sum(len(trace.y) for trace in fig.data)),
    )
    apply_plotly_theme(fig)
    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=list(map(str, categories)),
        ticklabelstandoff=10,
        autorange="reversed",
        automargin=True,
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_layout(margin_r=230 if group in {"tone", "degree"} else 150)
    return fig


def build_chord_figures(df: pd.DataFrame) -> dict[str, go.Figure]:
    """Build the tab and report in reading order, omitting inapplicable breakdowns."""
    from .analysis import _sort_model_names

    loops = df.loc[chord_mask(df)]
    if loops.empty:
        return {}
    models = _sort_model_names(loops["model"].unique())
    strict = loops[loops["overall_eligible"]].rename(columns={"overall_pass": "passed"})
    positions, failures = _observations(loops)
    figures = {
        "chord_strict_pass_rate": _rates(
            strict, "Strict pass rate · all selected checks", models
        ),
        "chord_accuracy": _rates(
            positions,
            "Chord accuracy · eligible positions",
            models,
            empty_message="No eligible chord progression positions",
        ),
        "chord_strict_by_case": _rates(
            strict, "Strict pass rate by case", models, "case_name"
        ),
    }
    if not positions.empty:
        for group, stem, label in [
            ("case_name", "accuracy_by_case", "case"),
            ("position", "by_position", "absolute position"),
            ("degree", "by_numeral", "degree and quality"),
        ]:
            figures[f"chord_{stem}"] = _rates(
                positions, f"Chord accuracy by {label}", models, group
            )
        tones = positions.melt(
            id_vars="model",
            value_vars=["missing", "extra"],
            var_name="tone",
            value_name="total",
        )
        tones["passed"] = tones["total"] > 0
        figures["chord_tones"] = _rates(
            tones, "Tone totals · share of positions affected", models, "tone"
        )
    # Each column denotes membership, so repeated failures count only once per loop.
    causes = failures.melt(id_vars="model", var_name="cause", value_name="passed")
    causes["passed"] = causes["passed"].eq(True)
    figures["chord_failures"] = _rates(
        causes,
        "Failures per category · share of all attempts (overlap allowed)",
        models,
        "cause",
        empty_message="No failures in this selection",
    )
    return figures
