"""Chord diagnostics from saved loop results. No MIDI is re-evaluated here."""

import pandas as pd
import plotly.graph_objects as go
from conductor_core.music import SCALE_INTERVALS, pitch_class_to_note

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
                                "notes": _note_detail(bar),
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
    return pd.DataFrame(
        positions,
        columns=[
            "model",
            "case_name",
            "notes",
            "position",
            "numeral",
            "degree",
            "passed",
            "missing",
            "extra",
        ],
    ), pd.DataFrame(failures)


def _note_detail(bar):
    lines = []
    for key in ("expected", "actual", "missing", "extra"):
        pitches = bar.get(f"{key}_pitch_classes", [])
        if pitches or key == "actual":
            names = " ".join(pitch_class_to_note(pc) for pc in pitches)
            lines.append(f"{key.title()}: {names or 'none'}")
    return "<br>".join(lines)


def _rate(values):
    if not len(values):
        return "N/A"
    passed = int(values.sum())
    return f"{passed}/{len(values)}  ({passed / len(values):.1%})"


def _table(headers, rows):
    from .analysis import PLOTLY_BG, PLOTLY_CARD_BG, PLOTLY_GRID, PLOTLY_TEXT

    fig = go.Figure(
        go.Table(
            header={
                "values": [f"<b>{h}</b>" for h in headers],
                "fill_color": PLOTLY_GRID,
                "align": "left",
                "height": 34,
                "line_width": 0,
            },
            cells={
                "values": list(zip(*rows, strict=True)),
                "fill_color": PLOTLY_CARD_BG,
                "align": "left",
                "height": 34,
                "line_color": PLOTLY_BG,
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=PLOTLY_BG,
        font={"color": PLOTLY_TEXT, "size": 13},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=min(400, 36 + 34 * len(rows)),
    )
    return fig


def _summary(loops, positions, models):
    rows = []
    for model in models:
        eligible = loops[(loops.model == model) & loops.overall_eligible]
        bars = positions[positions.model == model]
        tones = [
            f"{bars[k].sum()} in {(bars[k] > 0).sum()}/{len(bars)}"
            if len(bars)
            else "N/A"
            for k in ("missing", "extra")
        ]
        rows.append([model, _rate(eligible.overall_pass), _rate(bars.passed), *tones])
    return _table(
        ["Model", "Strict loops", "Correct chords", "Missing tones", "Extra tones"],
        rows,
    )


def _diagnostics(loops, failures, models):
    rows = []
    for model in models:
        subset = loops[loops.model == model]
        for key, label in CHORD_CHECKS.items():
            checks = [
                r[key] for r in subset.check_results if r.get(key, {}).get("eligible")
            ]
            if checks:
                passed = pd.Series([c["passed"] for c in checks])
                rows.append([model, label, _rate(passed), ""])
        for cause, values in (
            failures[failures.model == model].drop(columns="model").items()
        ):
            if values.any():
                rows.append([model, cause, "", _rate(values.eq(True))])
    if rows:
        return _table(
            ["Model", "Check or issue", "Passed / eligible", "Affected / attempts"],
            rows,
        )
    return None


def _matrix(data, rows, columns, *, progression=False):
    # Rows are (case, model) pairs in sequence view, model names elsewhere.
    grouped = data.groupby(
        ["case_name", "model", columns] if progression else ["model", columns]
    )
    keys = sorted(data[columns].unique())
    z, labels, details = [], [], []
    for row in rows:
        scores, text, hover = [], [], []
        for key in keys:
            group = (*row, key) if progression else (row, key)
            if group not in grouped.groups:
                scores.append(None)
                text.append("")
                hover.append("")
                continue
            cells = grouped.get_group(group)
            passed = cells.passed
            score = passed.mean()
            # A single sequence cell distinguishes omission from substitution.
            # All aggregate cells use the fraction of correct positions.
            omission = (
                progression
                and len(cells) == 1
                and not score
                and not cells.extra.iloc[0]
            )
            scores.append(-1 if omission else score)
            label = f"{int(passed.sum())}/{len(cells)}"
            detail = _rate(passed)
            if "numeral" in cells:
                numerals = ", ".join(sorted(set(cells.numeral)))
                detail += f"<br>{numerals}"
                if progression:
                    label = f"<b>{numerals}</b>  {label}"
                if len(cells) == 1:
                    detail += "<br>" + cells.notes.iloc[0]
                    if progression:
                        missing, extra = cells.missing.iloc[0], cells.extra.iloc[0]
                        result = (
                            "✓"
                            if score
                            else " ".join(
                                x
                                for x in [
                                    f"-{missing}" if missing else "",
                                    f"+{extra}" if extra else "",
                                ]
                                if x
                            )
                        )
                        label = f"<b>{numerals}</b>  {result}"
                else:
                    detail += f"<br>Missing tones: {cells.missing.sum()} · Extra tones: {cells.extra.sum()}"
            text.append(label)
            hover.append(detail)
        z.append(scores)
        labels.append(text)
        details.append(hover)
    return go.Heatmap(
        x=[str(k) for k in keys],
        y=[f"{case} · {model}" for case, model in rows] if progression else rows,
        z=z,
        text=labels,
        texttemplate="%{text}",
        textfont={"color": "white", "size": 13},
        customdata=details,
        hovertemplate="%{y}<br>%{x} · %{customdata}<extra></extra>",
        hoverongaps=False,
        xgap=4,
        ygap=4,
        zmin=-1,
        zmax=1,
        showscale=False,
        colorscale=[
            [0, "#89531c"],
            [0.5, "#823946"],
            [0.75, "#545877"],
            [1, "#146858"],
        ],
    )


def _switchable(title, views):
    from .analysis import apply_plotly_theme

    fig = go.Figure()
    buttons = []
    for i, (name, trace) in enumerate(views.items()):
        trace.visible = i == 0
        fig.add_trace(trace)
        buttons.append(
            {
                "label": name,
                "method": "update",
                "args": [
                    {"visible": [j == i for j in range(len(views))]},
                    {
                        "yaxis.autorange": "reversed",
                        "xaxis.autorange": True,
                        "height": 120 + 42 * len(trace.y),
                    },
                ],
            }
        )
    apply_plotly_theme(fig)
    fig.update_layout(
        title={
            "text": title,
            "x": 0,
            "y": 1,
            "yanchor": "top",
            "pad_t": 12,
            "font_size": 17,
        },
        margin={"t": 88, "b": 15, "l": 12, "r": 12},
        height=120 + 42 * len(fig.data[0].y),
        updatemenus=[
            {
                "type": "buttons",
                "buttons": buttons,
                "direction": "right",
                "x": 1,
                "xanchor": "right",
                "y": 1,
                "yanchor": "bottom",
                "pad": {"b": 26},
                "bgcolor": "#e3e8f0",
                "font": {"color": "#19233c"},
                "borderwidth": 0,
            }
        ]
        if len(views) > 1
        else [],
    )
    fig.update_xaxes(type="category", side="top", automargin=True, showgrid=False)
    fig.update_yaxes(
        type="category",
        autorange="reversed",
        automargin=True,
        showgrid=False,
        ticklabelstandoff=7,
    )
    return fig


def _tones(positions, models):
    from .analysis import apply_plotly_theme

    fig = go.Figure()
    for key, sign, color in [("missing", -1, "#f2b76a"), ("extra", 1, "#bd9aff")]:
        groups = [positions.loc[positions.model == model, key] for model in models]
        fig.add_bar(
            name=key.title(),
            orientation="h",
            y=models,
            x=[int(g.sum()) * sign for g in groups],
            marker_color=color,
            customdata=[
                f"{g.sum()} {key} tones<br>Affected positions: {_rate(g > 0)}"
                for g in groups
            ],
            hovertemplate="%{y}<br>%{customdata}<extra></extra>",
            text=[str(g.sum()) if g.sum() else "" for g in groups],
            textposition="outside",
            cliponaxis=False,
        )
    apply_plotly_theme(fig)
    limit = max(abs(x) for trace in fig.data for x in trace.x)
    fig.update_layout(
        title="Missing vs extra tones",
        barmode="relative",
        height=125 + 40 * len(models),
        margin={"t": 60, "b": 25, "r": 36, "l": 12},
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.1},
    )
    fig.update_xaxes(
        range=[-limit * 1.15, limit * 1.15],
        showticklabels=False,
        zerolinecolor="#ffffff",
    )
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def build_chord_figures(df):
    """Share compact views and their selectors between Dash and HTML exports."""
    from .analysis import _sort_model_names

    loops = df.loc[chord_mask(df)]
    if loops.empty:
        return {}
    models = _sort_model_names(loops["model"].unique())
    strict = loops[loops["overall_eligible"]].rename(columns={"overall_pass": "passed"})
    positions, failures = _observations(loops)
    figures = {"chord_summary": _summary(loops, positions, models)}
    if not positions.empty:
        rows = [
            (case, m)
            for case, group in positions.groupby("case_name")
            for m in models
            if m in group.model.values
        ]
        figures["chord_progression"] = _switchable(
            "Progression",
            {
                "Sequence": _matrix(positions, rows, "position", progression=True),
                "Position": _matrix(positions, models, "position"),
                "Roman numeral": _matrix(positions, models, "degree"),
            },
        )
        figures["chord_progression"].update_layout(
            title_subtitle_text="✓ Correct · - Missing tones · + Extra tones · Hover for notes and counts",
            title_subtitle_font_size=13,
        )
    if loops.case_name.nunique() > 1:
        views = {}
        if not strict.empty:
            views["Strict loops"] = _matrix(strict, models, "case_name")
        if not positions.empty:
            views["Chord accuracy"] = _matrix(positions, models, "case_name")
        if views:
            figures["chord_cases"] = _switchable("Case comparison", views)
    if not positions.empty and positions[["missing", "extra"]].any().any():
        figures["chord_tones"] = _tones(positions, models)
    diagnostics = _diagnostics(loops, failures, models)
    if diagnostics is not None:
        figures["chord_diagnostics"] = diagnostics
    return figures
