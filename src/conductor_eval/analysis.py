import json
import logging
import sys
from collections import defaultdict
from html import escape
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from conductor_core.music import (
    INTERVAL_NAMES,
    NOTE_NAMES,
    beats_to_duration_name,
    note_name_to_pitch_class,
    pitch_class_to_interval,
    pitch_class_to_note,
)
from dash import MATCH, Input, Output, State, dcc, html
from plotly.offline import get_plotlyjs

from conductor_eval.cases import SCHEMA_VERSION
from conductor_eval.chord_analysis import CHORD_CHECKS, build_chord_figures, chord_mask
from conductor_eval.outcomes import get_overall_status
from conductor_eval.paths import get_evaluations_dir

PLOTLY_BG = "#1a1a2e"
PLOTLY_GRID = "#2a2a4a"
PLOTLY_TEXT = "#e0e0e0"
PLOTLY_ACCENT = "#0f3460"
PLOTLY_CARD_BG = "#16213e"


def apply_plotly_theme(fig):
    """Apply the Conductor Eval dashboard theme to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor=PLOTLY_BG,
        plot_bgcolor=PLOTLY_BG,
        font={"color": PLOTLY_TEXT, "family": "Segoe UI, sans-serif"},
        xaxis={"gridcolor": PLOTLY_GRID, "zerolinecolor": PLOTLY_GRID},
        yaxis={"gridcolor": PLOTLY_GRID, "zerolinecolor": PLOTLY_GRID},
        margin={"l": 60, "r": 30, "t": 50, "b": 60},
    )
    return fig


logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_COLORS = px.colors.qualitative.Set2
_MAX_SCATTER_LABEL_LENGTH = 24
MODEL_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _model_sort_key(model):
    """Return a deterministic base-model and reasoning-effort sort key."""
    display_name = str(model)
    base_model = display_name
    effort = None

    if display_name.endswith(")") and " (" in display_name:
        base_model, effort = display_name.rsplit(" (", 1)
        effort = effort[:-1]

    normalized_effort = effort.casefold() if effort is not None else None
    if normalized_effort is None:
        variant_key = (0, -1, "")
    elif normalized_effort in MODEL_EFFORT_ORDER:
        variant_key = (1, MODEL_EFFORT_ORDER.index(normalized_effort), "")
    else:
        variant_key = (2, len(MODEL_EFFORT_ORDER), normalized_effort)

    return (base_model.casefold(), *variant_key, display_name.casefold(), display_name)


def _sort_model_names(models):
    """Sort display names with variants grouped by base model and effort."""
    return sorted(models, key=_model_sort_key)


def _sort_by_model(frame, column="model"):
    """Return a DataFrame ordered by the shared model display-name scheme."""
    order = {
        model: index
        for index, model in enumerate(_sort_model_names(frame[column].unique()))
    }
    return frame.sort_values(column, key=lambda values: values.map(order)).reset_index(
        drop=True
    )


def _successful_latency_rows(df):
    """Return rows with a measured successful-generation latency."""
    return df.loc[df["api_latency"].notna()]


def _known_cost_rows(df):
    """Return rows whose provider reported a numeric generation cost."""
    return df.loc[df["cost"].notna()]


def _eligible_overall_rows(df):
    """Return rows with an overall result that is eligible for pass-rate denominators."""
    return df.loc[df["overall_pass"].notna()]


def _overall_pass_rate_percent(df):
    """Return the eligible overall pass rate as a percentage, defaulting to zero."""
    eligible = _eligible_overall_rows(df)
    return eligible["overall_pass"].mean() * 100 if not eligible.empty else 0.0


def _format_pass_rate_summary(passed, eligible_count, exception_counts):
    """Return compact pass-rate text and color for overview summaries."""
    if eligible_count:
        pass_rate = round(passed / eligible_count * 100, 1)
        value = f"{pass_rate}%"
        eligible_summary = f"{passed} / {eligible_count} eligible passed"
        color = "#2ecc71" if pass_rate >= 50 else "#e74c3c"
    else:
        value = "N/A"
        eligible_summary = "No eligible generations"
        color = "#5dade2"

    nonzero_exceptions = [(name, count) for name, count in exception_counts if count]
    if not nonzero_exceptions:
        exception_summary = "No generation errors"
    elif len(nonzero_exceptions) > 1:
        exception_summary = (
            f"{sum(count for _, count in nonzero_exceptions)} run exceptions"
        )
    else:
        name, count = nonzero_exceptions[0]
        labels = {
            "ineligible": "ineligible",
            "generation_error": "generation error"
            if count == 1
            else "generation errors",
            "rate_limited": "rate limited",
            "check_error": "check error" if count == 1 else "check errors",
        }
        exception_summary = f"{count} {labels[name]}"

    return value, eligible_summary, exception_summary, color


# Plotly textposition options mapped to angles (degrees, counter-clockwise from +x axis).
# The label is placed in the direction of the angle relative to the marker.
_TEXT_POSITIONS = [
    (0, "middle right"),
    (45, "top right"),
    (90, "top center"),
    (135, "top left"),
    (180, "middle left"),
    (225, "bottom left"),
    (270, "bottom center"),
    (315, "bottom right"),
]


def compute_text_positions(x_vals, y_vals, y_bounds=None):
    """Compute boundary-aware text positions that minimize scatter-label overlap.

    Uses a repulsion-based approach: for each point, computes a net repulsion vector
    from all other points (weighted by inverse squared distance in normalized space),
    then places the label in the direction that points away from the densest region.
    Labels near horizontal or vertical extremes are directed inward so their text
    remains in the plotting area.

    Args:
        x_vals (list | pd.Series): X coordinates of the scatter points.
        y_vals (list | pd.Series): Y coordinates of the scatter points.
        y_bounds (tuple[float, float] | None): Visible y-axis bounds. When provided,
            boundary checks use the plot range instead of the observed data range.

    Returns:
        list[str]: A list of Plotly textposition strings, one per point.
    """
    import math

    xs = list(x_vals)
    ys = list(y_vals)
    n = len(xs)

    if not n:
        return []

    # Normalize to [0, 1] so x and y distances are comparable
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = y_bounds if y_bounds is not None else (min(ys), max(ys))
    xn = [(v - x_min) / (x_max - x_min) for v in xs] if x_max != x_min else [0.5] * n
    yn = [(v - y_min) / (y_max - y_min) for v in ys] if y_max != y_min else [0.5] * n

    positions = []
    for i in range(n):
        # Sum repulsion vectors from all other points
        rx, ry = 0.0, 0.0
        for j in range(n):
            if i == j:
                continue
            dx = xn[i] - xn[j]
            dy = yn[i] - yn[j]
            dist_sq = dx * dx + dy * dy
            if dist_sq < 1e-12:
                # Near-identical points: push in arbitrary direction
                rx += 0.0
                ry += 1.0
                continue
            # Inverse-square weighting so nearby points dominate
            weight = 1.0 / dist_sq
            rx += dx * weight
            ry += dy * weight

        best_pos = "top center"
        if abs(rx) >= 1e-9 or abs(ry) >= 1e-9:
            angle = math.degrees(math.atan2(ry, rx)) % 360

            # Find the closest named position
            best_diff = 360.0
            for ref_angle, pos_name in _TEXT_POSITIONS:
                diff = abs(angle - ref_angle)
                if diff > 180:
                    diff = 360 - diff
                if diff < best_diff:
                    best_diff = diff
                    best_pos = pos_name

        if xn[i] <= 0.1:
            best_pos = {
                "top left": "top right",
                "top center": "top right",
                "middle left": "middle right",
                "bottom left": "bottom right",
                "bottom center": "bottom right",
            }.get(best_pos, best_pos)
        elif xn[i] >= 0.9:
            best_pos = {
                "top right": "top left",
                "top center": "top left",
                "middle right": "middle left",
                "bottom right": "bottom left",
                "bottom center": "bottom left",
            }.get(best_pos, best_pos)

        if yn[i] <= 0.1:
            best_pos = {
                "bottom left": "top left",
                "bottom center": "top center",
                "bottom right": "top right",
            }.get(best_pos, best_pos)
        elif yn[i] >= 0.9:
            best_pos = {
                "top left": "bottom left",
                "top center": "bottom center",
                "top right": "bottom right",
            }.get(best_pos, best_pos)

        positions.append(best_pos)

    return positions


def _padded_axis_bounds(values, padding=0.08):
    """Return deterministic numeric bounds with room around the outer markers."""
    values = list(values)
    value_min = min(values)
    value_max = max(values)
    span = value_max - value_min
    if span == 0:
        span = max(abs(value_min) * 0.1, 1.0)
    return value_min - span * padding, value_max + span * padding


def _label_rectangles_overlap(first, second, margin=0.006):
    """Return whether two normalized label rectangles overlap."""
    return not (
        first[1] + margin <= second[0]
        or second[1] + margin <= first[0]
        or first[3] + margin <= second[2]
        or second[3] + margin <= first[2]
    )


def compute_scatter_label_layout(
    x_vals,
    y_vals,
    labels,
    *,
    x_bounds=None,
    y_bounds=None,
    plot_width=600,
    plot_height=340,
):
    """Place scatter labels inside the plot without overlapping one another.

    The search works in normalized plot coordinates so x/y units do not affect
    collision detection. Labels are greedily assigned the closest available slot,
    with crowded points and wider labels placed first. The returned rectangles are
    useful for regression tests and are not passed to Plotly.
    """
    xs = list(x_vals)
    ys = list(y_vals)
    labels = [str(label) for label in labels]
    if not (len(xs) == len(ys) == len(labels)):
        raise ValueError("x values, y values, and labels must have equal lengths")
    if not xs:
        return []

    x_bounds = x_bounds or _padded_axis_bounds(xs)
    y_bounds = y_bounds or _padded_axis_bounds(ys)
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    x_span = x_max - x_min
    y_span = y_max - y_min
    xn = [(value - x_min) / x_span for value in xs]
    yn = [(value - y_min) / y_span for value in ys]
    preferred = compute_text_positions(xs, ys, y_bounds=y_bounds)
    direction_by_position = {
        "middle right": (1, 0),
        "top right": (1, 1),
        "top center": (0, 1),
        "top left": (-1, 1),
        "middle left": (-1, 0),
        "bottom left": (-1, -1),
        "bottom center": (0, -1),
        "bottom right": (1, -1),
    }

    widths = [
        min(0.45, max(0.08, (len(label) * 6.4 + 10) / plot_width)) for label in labels
    ]
    height = 18 / plot_height
    crowding = [
        sum(
            1
            for other in range(len(xs))
            if other != index
            and (xn[index] - xn[other]) ** 2 + (yn[index] - yn[other]) ** 2 < 0.04
        )
        for index in range(len(xs))
    ]
    placement_order = sorted(
        range(len(xs)),
        key=lambda index: (-crowding[index], -widths[index], index),
    )

    placed_rectangles = []
    layouts = [None] * len(xs)
    grid_steps = 80
    for index in placement_order:
        width = widths[index]
        half_width = width / 2
        half_height = height / 2
        preferred_x, preferred_y = direction_by_position[preferred[index]]
        candidates = []

        for y_step in range(grid_steps + 1):
            center_y = half_height + (1 - height) * y_step / grid_steps
            for x_step in range(grid_steps + 1):
                center_x = half_width + (1 - width) * x_step / grid_steps
                dx = center_x - xn[index]
                dy = center_y - yn[index]
                distance = dx * dx + dy * dy
                magnitude = (distance**0.5) or 1.0
                alignment = (dx * preferred_x + dy * preferred_y) / magnitude
                candidates.append((distance - alignment * 0.002, center_x, center_y))

        candidates.sort(
            key=lambda candidate: (candidate[0], candidate[2], candidate[1])
        )
        for _, center_x, center_y in candidates:
            rectangle = (
                center_x - half_width,
                center_x + half_width,
                center_y - half_height,
                center_y + half_height,
            )
            if any(
                _label_rectangles_overlap(rectangle, placed)
                for placed in placed_rectangles
            ):
                continue

            placed_rectangles.append(rectangle)
            layouts[index] = {
                "point_x": xs[index],
                "point_y": ys[index],
                "label_x": x_min + center_x * x_span,
                "label_y": y_min + center_y * y_span,
                "text": labels[index],
                "rect": rectangle,
            }
            break

        if layouts[index] is None:
            raise ValueError(
                "scatter plot is too crowded to place every label without overlap"
            )

    return layouts


def _add_scatter_labels(
    fig,
    x_vals,
    y_vals,
    labels,
    *,
    x_bounds,
    y_bounds=(0, 105),
    plot_width=600,
):
    """Add collision-aware Plotly annotations with leader lines."""
    compact_labels = [_compact_model_label(label) for label in labels]
    layouts = compute_scatter_label_layout(
        x_vals,
        y_vals,
        compact_labels,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        plot_width=plot_width,
    )
    for layout in layouts:
        fig.add_annotation(
            x=layout["point_x"],
            y=layout["point_y"],
            ax=layout["label_x"],
            ay=layout["label_y"],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text=layout["text"],
            showarrow=True,
            arrowhead=0,
            arrowsize=0.5,
            arrowwidth=0.75,
            arrowcolor="#888",
            standoff=5,
            bgcolor="rgba(26, 26, 46, 0.88)",
            borderpad=1,
            font={"size": 11, "color": PLOTLY_TEXT},
        )


def _compact_model_label(model):
    """Shorten long chart labels while preserving identifying prefixes and suffixes."""
    label = str(model)
    if len(label) <= _MAX_SCATTER_LABEL_LENGTH:
        return label

    prefix_length = (_MAX_SCATTER_LABEL_LENGTH - 1) // 2
    suffix_length = _MAX_SCATTER_LABEL_LENGTH - prefix_length - 1
    return f"{label[:prefix_length]}…{label[-suffix_length:]}"


def _read_versioned_json(path):
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    version = data.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: unsupported or missing schema_version "
            f"{version!r}, expected {SCHEMA_VERSION}"
        )
    return data


def load_run(run_path):
    """Load all evaluation data from a run directory into a DataFrame.

    Recursively walks the results/ tree, reads every test_results.json,
    and flattens each into a single row.

    Args:
        run_path (str): Path to the run directory.

    Returns:
        tuple: (pd.DataFrame of all results, dict of config, dict of summary)
    """
    run_path = Path(run_path)

    config = _read_versioned_json(run_path / "config.json")

    # Load summary
    summary_path = run_path / "summary.json"
    summary = {}
    if summary_path.exists():
        with summary_path.open(encoding="utf-8") as f:
            summary = json.load(f)

    # Collect all test_results.json files
    rows = []
    results_dir = run_path / "results"
    if not results_dir.exists():
        logger.warning("No results directory found in %s", run_path)
        return pd.DataFrame(), config, summary

    for tr_path in results_dir.rglob("test_results.json"):
        result = _read_versioned_json(tr_path)

        # Result metadata is authoritative; task directory names have no semantics.
        cfg = result.get("config", {})
        variation = cfg.get("variation_name", "unknown")

        tests = result.get("tests", {})
        metrics = result.get("metrics", {})

        # Scale test details
        scale_test = tests.get("scale", {})
        duration_test = tests.get("duration", {})
        monophony_test = tests.get("monophony", {})
        polyphony_test = tests.get("polyphony", {})
        chord_progression_test = tests.get("chord_progression", {})
        harmonic_rhythm_test = tests.get("harmonic_rhythm", {})
        chord_event_positions_test = tests.get("chord_event_positions", {})
        chord_spans_test = tests.get("chord_spans", {})
        chord_release_test = tests.get("chord_release", {})
        chord_roll_test = tests.get("chord_roll", {})
        overall_status = get_overall_status(result)

        row = {
            "case_name": result["case_name"],
            "test_params": result["test_params"],
            "selected_tests": list(dict.fromkeys(["scale", *result["test_params"]])),
            "check_results": tests,
            "task_id": result.get("task_id", ""),
            "model": result.get("model", "unknown"),
            "provider": result.get("provider", "unknown"),
            "prompt": result.get("prompt", ""),
            "original_prompt": result.get("original_prompt", ""),
            "root": result.get("root", ""),
            "scale": result.get("scale", ""),
            "variation": variation,
            # Config
            "use_thinking": cfg.get("use_thinking", False),
            "effort": cfg.get("effort"),
            "temperature": cfg.get("temperature", 0.0),
            # Metrics
            "api_latency": metrics.get("api_latency"),
            "attempt_latency": metrics.get(
                "attempt_latency", metrics.get("api_latency")
            ),
            "cost": metrics.get("cost"),
            "cost_available": metrics.get(
                "cost_available", metrics.get("cost") is not None
            ),
            # Overall
            "overall_pass": (
                overall_status == "passed"
                if overall_status in {"passed", "failed"}
                else None
            ),
            "overall_status": overall_status,
            "overall_eligible": overall_status in {"passed", "failed"},
            "error": result.get("error"),
            # Scale test
            "scale_ran": scale_test.get("ran", False),
            "scale_total": scale_test.get("total", 0),
            "scale_correct": scale_test.get("correct", 0),
            "scale_incorrect": scale_test.get("incorrect", 0),
            "scale_pitches_correct": scale_test.get("pitches", {}).get("correct", []),
            "scale_pitches_incorrect": scale_test.get("pitches", {}).get(
                "incorrect", []
            ),
            # Duration test
            "duration_ran": duration_test.get("ran", False),
            "duration_total": duration_test.get("total", 0),
            "duration_correct": duration_test.get("correct", 0),
            "duration_incorrect": duration_test.get("incorrect", 0),
            "duration_lengths": duration_test.get("lengths", {}),
            "duration_param": duration_test.get("params", {}).get("duration", ""),
            # Texture tests
            "monophony_ran": monophony_test.get("ran", False),
            "monophony_eligible": monophony_test.get(
                "eligible", monophony_test.get("ran", False)
            ),
            "monophony_pass": monophony_test.get("passed", False),
            "monophony_max_polyphony": monophony_test.get("max_polyphony", 0),
            "monophony_distribution": monophony_test.get("polyphony_distribution", {}),
            "monophony_percentages": monophony_test.get("polyphony_percentages", {}),
            "polyphony_ran": polyphony_test.get("ran", False),
            "polyphony_eligible": polyphony_test.get(
                "eligible", polyphony_test.get("ran", False)
            ),
            "polyphony_pass": polyphony_test.get("passed", False),
            "polyphony_max_polyphony": polyphony_test.get("max_polyphony", 0),
            "polyphony_min_voices": polyphony_test.get("params", {}).get(
                "min_voices", polyphony_test.get("min_voices")
            ),
            "polyphony_distribution": polyphony_test.get("polyphony_distribution", {}),
            "polyphony_percentages": polyphony_test.get("polyphony_percentages", {}),
            # Chord identity test
            "chord_progression_ran": chord_progression_test.get("ran", False),
            "chord_progression_pass": chord_progression_test.get("passed", False),
            "chord_progression_params": chord_progression_test.get("params", {}),
            "chord_progression_bars": chord_progression_test.get("bars", []),
            # Harmonic rhythm test
            "harmonic_rhythm_ran": harmonic_rhythm_test.get("ran", False),
            "harmonic_rhythm_pass": harmonic_rhythm_test.get("passed", False),
            "harmonic_rhythm_missing_onsets": harmonic_rhythm_test.get(
                "missing_onsets", []
            ),
            "harmonic_rhythm_unexpected_onsets": harmonic_rhythm_test.get(
                "unexpected_onsets", []
            ),
            # Chord event-position test
            "chord_event_positions_ran": chord_event_positions_test.get("ran", False),
            "chord_event_positions_pass": chord_event_positions_test.get(
                "passed", False
            ),
            "chord_event_positions_missing": chord_event_positions_test.get(
                "missing_positions", []
            ),
            "chord_event_positions_unexpected": chord_event_positions_test.get(
                "unexpected_positions", []
            ),
            # Chord span, release, and roll tests
            "chord_spans_ran": chord_spans_test.get("ran", False),
            "chord_spans_pass": chord_spans_test.get("passed", False),
            "chord_spans_failed_spans": [
                span["span"]
                for span in chord_spans_test.get("spans", [])
                if not span.get("passed", False)
            ],
            "chord_release_ran": chord_release_test.get("ran", False),
            "chord_release_pass": chord_release_test.get("passed", False),
            "chord_release_failed_spans": [
                span["span"]
                for span in chord_release_test.get("spans", [])
                if not span.get("passed", False)
            ],
            "chord_roll_ran": chord_roll_test.get("ran", False),
            "chord_roll_pass": chord_roll_test.get("passed", False),
            "chord_roll_failed_spans": [
                span["span"]
                for span in chord_roll_test.get("spans", [])
                if not span.get("passed", False)
            ],
        }
        for check in CHORD_CHECKS:
            row[f"{check}_eligible"] = tests.get(check, {}).get("eligible", False)
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        # Compute derived columns
        df["has_error"] = df["error"].apply(lambda x: isinstance(x, str) and len(x) > 0)
        df["scale_accuracy"] = df.apply(
            lambda r: (
                r["scale_correct"] / r["scale_total"] if r["scale_total"] > 0 else None
            ),
            axis=1,
        )
        df["duration_accuracy"] = df.apply(
            lambda r: (
                r["duration_correct"] / r["duration_total"]
                if r["duration_total"] > 0
                else None
            ),
            axis=1,
        )
        df["scale_pass"] = df.apply(
            lambda r: (
                r["scale_incorrect"] == 0 and r["scale_ran"] and r["scale_total"] > 0
            ),
            axis=1,
        )
        df["duration_pass"] = df.apply(
            lambda r: (
                r["duration_incorrect"] == 0
                and r["duration_ran"]
                and r["duration_total"] > 0
            ),
            axis=1,
        )
        for test_name in (
            "monophony",
            "polyphony",
            "chord_progression",
            "harmonic_rhythm",
            "chord_event_positions",
            "chord_spans",
            "chord_release",
            "chord_roll",
        ):
            df[f"{test_name}_pass"] = df[f"{test_name}_ran"] & df[
                f"{test_name}_pass"
            ].fillna(False)

        df["polyphony_voice_shortfall"] = df.apply(
            lambda r: (
                max(r["polyphony_min_voices"] - r["polyphony_max_polyphony"], 0)
                if r["polyphony_ran"] and pd.notna(r["polyphony_min_voices"])
                else None
            ),
            axis=1,
        )
        df["chord_progression_failed_bars"] = df.apply(
            lambda r: (
                [
                    bar
                    for bar in r["chord_progression_bars"]
                    if not bar.get("passed", False)
                ]
                if r["chord_progression_ran"]
                else []
            ),
            axis=1,
        )

        # Build model instance names when reasoning is being tested.
        # This overwrites the "model" column so every existing chart function
        # automatically renders model+effort instances with zero code changes.
        df["base_model"] = df["model"].copy()
        if config.get("test_reasoning", False):

            def _instance_name(row):
                if row["effort"] is not None and pd.notna(row["effort"]):
                    return f"{row['base_model']} ({row['effort']})"
                if row["use_thinking"]:
                    return f"{row['base_model']} (reasoning)"
                return row["base_model"]

            df["model"] = df.apply(_instance_name, axis=1)

            # For legacy toggle models (no effort, but both thinking=True and
            # thinking=False rows exist for the same base model), tag the
            # non-thinking rows as "(standard)" so they are distinguishable.
            for base in df["base_model"].unique():
                mask = df["base_model"] == base
                subset = df.loc[mask]
                no_effort = subset["effort"].isna().all()
                has_thinking = subset["use_thinking"].any()
                has_standard = not subset["use_thinking"].all()
                if no_effort and has_thinking and has_standard:
                    std_mask = mask & ~df["use_thinking"]
                    df.loc[std_mask, "model"] = (
                        df.loc[std_mask, "base_model"] + " (standard)"
                    )

    logger.info("Loaded %d results from %s", len(df), run_path)
    return df, config, summary


def list_available_runs(base_dir=None):
    """List available evaluation runs in the base directory.

    Args:
        base_dir (str | Path | None): Base directory containing run
            subdirectories. Uses Eval's default evaluations directory when
            omitted.

    Returns:
        list[Path]: Sorted list of run directory paths.
    """
    base = get_evaluations_dir() if base_dir is None else Path(base_dir)
    if not base.exists():
        return []
    return [
        d for d in sorted(base.iterdir()) if d.is_dir() and (d / "config.json").exists()
    ]


def select_run_interactive(base_dir=None):
    """Prompt user to select a run from available runs.

    Args:
        base_dir (str | Path | None): Base directory containing run
            subdirectories. Uses Eval's default evaluations directory when
            omitted.

    Returns:
        Path: Selected run directory path.
    """
    base_dir = get_evaluations_dir() if base_dir is None else Path(base_dir)
    runs = list_available_runs(base_dir)
    if not runs:
        print(f"No evaluation runs found in '{base_dir}/'")
        sys.exit(1)

    print("\nAvailable evaluation runs:")
    print("-" * 60)
    for i, run in enumerate(runs, 1):
        # Try to load config for a nice display
        try:
            with (run / "config.json").open() as f:
                cfg = json.load(f)
            name = cfg.get("run_name", run.name)
            ts = cfg.get("timestamp", "")
            models = [m[1] if isinstance(m, list) else m for m in cfg.get("models", [])]
            model_count = len(models)
            print(f"  [{i}] {name}  ({ts}, {model_count} models)")
        except Exception:  # noqa: PERF203 - each malformed run should be skipped independently
            print(f"  [{i}] {run.name}")
    print("-" * 60)

    while True:
        try:
            choice = input(f"Select a run (1-{len(runs)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(runs):
                return runs[idx]
            print(f"Please enter a number between 1 and {len(runs)}")
        except (ValueError, EOFError):  # noqa: PERF203 - retrying user input requires this loop
            print("Invalid input. Please enter a number.")


def apply_filters(df, models, roots, scales, variations, cases=None):
    """Apply global filter selections to the DataFrame.

    Args:
        df (pd.DataFrame): Full results DataFrame.
        models (list): Selected model names.
        roots (list): Selected root notes.
        scales (list): Selected scale types.
        variations (list): Selected variation types.
        cases (list): Selected case names.

    Returns:
        pd.DataFrame: Filtered DataFrame.
    """
    filtered = df.copy()
    if models:
        filtered = filtered[filtered["model"].isin(models)]
    if roots:
        filtered = filtered[filtered["root"].isin(roots)]
    if scales:
        filtered = filtered[filtered["scale"].isin(scales)]
    if variations:
        filtered = filtered[filtered["variation"].isin(variations)]
    if cases:
        filtered = filtered[filtered["case_name"].isin(cases)]
    return filtered


def _rate_labels_and_counts(rates, numerators, denominators):
    """Return consistent rate labels and Plotly customdata count pairs."""
    labels = [
        f"{rate:.1f}% ({int(numerator)}/{int(denominator)})"
        for rate, numerator, denominator in zip(
            rates, numerators, denominators, strict=False
        )
    ]
    counts = list(
        zip(
            pd.Series(numerators).astype(int),
            pd.Series(denominators).astype(int),
            strict=False,
        )
    )
    return labels, counts


def _rate_hover_template(
    category_label,
    *,
    rate_label="Pass rate",
    numerator_label="Passed",
    denominator_label="Executed",
    rate_value="%{y:.1f}",
):
    """Build shared hover text for aggregate rate charts."""
    return (
        f"{category_label}<br>{rate_label}: {rate_value}%<br>"
        f"{numerator_label}: %{{customdata[0]}}<br>"
        f"{denominator_label}: %{{customdata[1]}}<extra></extra>"
    )


def build_pass_rate_by_model(df):
    """Build horizontal bar chart of overall pass rate by model.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Bar chart figure.
    """
    df = _eligible_overall_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    stats = (
        df.groupby("model")
        .agg(
            tested=("overall_pass", "count"),
            passed=("overall_pass", "sum"),
        )
        .reset_index()
    )
    stats["pass_rate"] = (stats["passed"] / stats["tested"] * 100).round(1)
    stats = _sort_by_model(stats)
    labels, counts = _rate_labels_and_counts(
        stats["pass_rate"], stats["passed"], stats["tested"]
    )

    fig = go.Figure(
        go.Bar(
            x=stats["pass_rate"],
            y=stats["model"],
            orientation="h",
            text=labels,
            textposition="auto",
            customdata=counts,
            hovertemplate=_rate_hover_template(
                "Model: %{y}",
                rate_value="%{x:.1f}",
                denominator_label="Eligible generations",
            ),
            marker_color=[
                MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(stats))
            ],
        )
    )
    fig.update_layout(
        title="Overall Pass Rate by Model",
        xaxis_title="Pass Rate (%)",
        yaxis_title="",
        xaxis={"range": [0, 105]},
        yaxis={"autorange": "reversed"},
    )
    return apply_plotly_theme(fig)


def _empty_performance_figure(title, message):
    """Build a themed empty state for a model-performance section."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"color": PLOTLY_TEXT, "size": 14},
    )
    fig.update_layout(title=title, xaxis={"visible": False}, yaxis={"visible": False})
    return apply_plotly_theme(fig)


def _add_check_pass_rate_trace(fig, eligible, pass_column, trace_name):
    """Add one passed/executed model trace from rows where a check ran."""
    if eligible.empty:
        return

    stats = (
        eligible.groupby("model")[pass_column]
        .agg(tested="count", passed="sum")
        .reset_index()
    )
    stats = _sort_by_model(stats)
    stats["pass_rate"] = (stats["passed"] / stats["tested"] * 100).round(1)
    labels, counts = _rate_labels_and_counts(
        stats["pass_rate"], stats["passed"], stats["tested"]
    )
    fig.add_trace(
        go.Bar(
            name=trace_name,
            x=stats["model"],
            y=stats["pass_rate"],
            text=labels,
            textposition="auto",
            customdata=counts,
            hovertemplate=_rate_hover_template(
                f"Model: %{{x}}<br>Check: {trace_name}",
            ),
        )
    )


def _finish_check_pass_rate_figure(fig, title):
    """Apply the shared grouped pass-rate layout."""
    fig.update_layout(
        barmode="group",
        title=title,
        xaxis_title="Model",
        yaxis_title="Pass Rate (%)",
        yaxis={"range": [0, 105]},
    )
    return apply_plotly_theme(fig)


def build_duration_adherence_by_model(df):
    """Build duration pass rates by model for quarter- and eighth-note cases."""
    title = "Duration Adherence by Model and Note Length"
    has_duration_evidence = df["duration_total"] > 0 if "duration_total" in df else True
    eligible = df[
        df["duration_ran"]
        & has_duration_evidence
        & df["duration_param"].isin(["quarter", "eighth"])
    ]
    if eligible.empty:
        return _empty_performance_figure(
            title, "No quarter- or eighth-note duration data"
        )

    fig = go.Figure()
    for duration, label in (("quarter", "Quarter Notes"), ("eighth", "Eighth Notes")):
        _add_check_pass_rate_trace(
            fig,
            eligible[eligible["duration_param"] == duration],
            "duration_pass",
            label,
        )
    return _finish_check_pass_rate_figure(fig, title)


def build_texture_performance_by_model(df):
    """Build monophony and polyphony pass rates from eligible generations."""
    title = "Texture Performance by Model"
    monophony_eligible = (
        df["monophony_eligible"] if "monophony_eligible" in df else df["monophony_ran"]
    )
    polyphony_eligible = (
        df["polyphony_eligible"] if "polyphony_eligible" in df else df["polyphony_ran"]
    )
    if not (monophony_eligible.any() or polyphony_eligible.any()):
        return _empty_performance_figure(title, "No texture checks ran")

    fig = go.Figure()
    _add_check_pass_rate_trace(
        fig, df[monophony_eligible], "monophony_pass", "Monophony"
    )
    _add_check_pass_rate_trace(
        fig, df[polyphony_eligible], "polyphony_pass", "Polyphony"
    )
    return _finish_check_pass_rate_figure(fig, title)


def build_model_root_heatmap(df):
    """Build heatmap of pass rate at each (model, root) intersection.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Heatmap figure.
    """
    df = _eligible_overall_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    grouped = (
        df.groupby(["model", "root"])["overall_pass"]
        .agg(passed="sum", tested="count")
        .reset_index()
    )
    grouped["pass_rate"] = (grouped["passed"] / grouped["tested"] * 100).round(1)
    pivot = grouped.pivot(index="model", columns="root", values="pass_rate")
    pivot = pivot.reindex(_sort_model_names(pivot.index))
    passed = (
        grouped.pivot(index="model", columns="root", values="passed")
        .reindex_like(pivot)
        .fillna(0)
    )
    tested = (
        grouped.pivot(index="model", columns="root", values="tested")
        .reindex_like(pivot)
        .fillna(0)
    )
    counts = [
        [
            [int(passed.iloc[row, col]), int(tested.iloc[row, col])]
            for col in range(len(pivot.columns))
        ]
        for row in range(len(pivot.index))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            text=pivot.values,
            texttemplate="%{text:.1f}%",
            customdata=counts,
            hovertemplate=_rate_hover_template(
                "Model: %{y}<br>Root: %{x}",
                denominator_label="Eligible generations",
                rate_value="%{z:.1f}",
            ),
            colorscale="RdYlGn",
            zmin=0,
            zmax=100,
            colorbar={"title": "Pass %"},
        )
    )
    fig.update_layout(
        title="Pass Rate: Model x Root",
        xaxis_title="Root",
        yaxis_title="Model",
        yaxis={"autorange": "reversed"},
    )
    return apply_plotly_theme(fig)


def build_major_vs_minor_by_model(df):
    """Build grouped bar chart comparing major vs minor pass rates per model.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Grouped bar chart figure.
    """
    df = _eligible_overall_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    models = _sort_model_names(df["model"].unique())
    major_rates = []
    minor_rates = []
    major_passed = []
    minor_passed = []
    major_tested = []
    minor_tested = []

    for model in models:
        mdf = df[df["model"] == model]
        maj = mdf[mdf["scale"] == "major"]
        mn = mdf[mdf["scale"] == "minor"]
        major_rates.append(
            round(maj["overall_pass"].mean() * 100, 1) if len(maj) > 0 else 0
        )
        minor_rates.append(
            round(mn["overall_pass"].mean() * 100, 1) if len(mn) > 0 else 0
        )
        major_passed.append(int(maj["overall_pass"].sum()))
        minor_passed.append(int(mn["overall_pass"].sum()))
        major_tested.append(len(maj))
        minor_tested.append(len(mn))

    major_labels, major_counts = _rate_labels_and_counts(
        major_rates, major_passed, major_tested
    )
    minor_labels, minor_counts = _rate_labels_and_counts(
        minor_rates, minor_passed, minor_tested
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Major",
            x=models,
            y=major_rates,
            text=major_labels,
            textposition="auto",
            customdata=major_counts,
            hovertemplate=_rate_hover_template(
                "Model: %{x}<br>Scale: Major", denominator_label="Eligible generations"
            ),
            marker_color="#5dade2",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Minor",
            x=models,
            y=minor_rates,
            text=minor_labels,
            textposition="auto",
            customdata=minor_counts,
            hovertemplate=_rate_hover_template(
                "Model: %{x}<br>Scale: Minor", denominator_label="Eligible generations"
            ),
            marker_color="#e74c3c",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Major vs Minor Pass Rate by Model",
        xaxis_title="Model",
        yaxis_title="Pass Rate (%)",
        yaxis={"range": [0, 105]},
    )
    return apply_plotly_theme(fig)


def build_root_pass_rate(df):
    """Build bar chart of pass rate by root note.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Bar chart figure.
    """
    df = _eligible_overall_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    stats = (
        df.groupby("root")
        .agg(
            tested=("overall_pass", "count"),
            passed=("overall_pass", "sum"),
        )
        .reset_index()
    )
    stats["pass_rate"] = (stats["passed"] / stats["tested"] * 100).round(1)
    stats = stats.sort_values("pass_rate", ascending=False)
    labels, counts = _rate_labels_and_counts(
        stats["pass_rate"], stats["passed"], stats["tested"]
    )

    fig = go.Figure(
        go.Bar(
            x=stats["root"],
            y=stats["pass_rate"],
            text=labels,
            textposition="auto",
            customdata=counts,
            hovertemplate=_rate_hover_template(
                "Root: %{x}", denominator_label="Eligible generations"
            ),
            marker_color="#5dade2",
        )
    )
    fig.update_layout(
        title="Pass Rate by Root Note",
        xaxis_title="Root Note",
        yaxis_title="Pass Rate (%)",
        yaxis={"range": [0, 105]},
    )
    return apply_plotly_theme(fig)


def build_root_scale_grouped(df):
    """Build grouped bar chart of major/minor pass rates per root note.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Grouped bar chart figure.
    """
    df = _eligible_overall_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    roots = sorted(df["root"].unique())
    major_rates = []
    minor_rates = []
    major_passed = []
    minor_passed = []
    major_tested = []
    minor_tested = []

    for root in roots:
        rdf = df[df["root"] == root]
        maj = rdf[rdf["scale"] == "major"]
        mn = rdf[rdf["scale"] == "minor"]
        major_rates.append(
            round(maj["overall_pass"].mean() * 100, 1) if len(maj) > 0 else 0
        )
        minor_rates.append(
            round(mn["overall_pass"].mean() * 100, 1) if len(mn) > 0 else 0
        )
        major_passed.append(int(maj["overall_pass"].sum()))
        minor_passed.append(int(mn["overall_pass"].sum()))
        major_tested.append(len(maj))
        minor_tested.append(len(mn))

    major_labels, major_counts = _rate_labels_and_counts(
        major_rates, major_passed, major_tested
    )
    minor_labels, minor_counts = _rate_labels_and_counts(
        minor_rates, minor_passed, minor_tested
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Major",
            x=roots,
            y=major_rates,
            text=major_labels,
            textposition="auto",
            customdata=major_counts,
            hovertemplate=_rate_hover_template(
                "Root: %{x}<br>Scale: Major", denominator_label="Eligible generations"
            ),
            marker_color="#5dade2",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Minor",
            x=roots,
            y=minor_rates,
            text=minor_labels,
            textposition="auto",
            customdata=minor_counts,
            hovertemplate=_rate_hover_template(
                "Root: %{x}<br>Scale: Minor", denominator_label="Eligible generations"
            ),
            marker_color="#e74c3c",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Pass Rate by Root Note (Major vs Minor)",
        xaxis_title="Root Note",
        yaxis_title="Pass Rate (%)",
        yaxis={"range": [0, 105]},
    )
    return apply_plotly_theme(fig)


def build_root_scale_heatmap(df):
    """Build heatmap of pass rate across all root x scale combinations.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Heatmap figure.
    """
    df = _eligible_overall_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    # Create combined label
    df_copy = df.copy()
    df_copy["root_scale"] = df_copy["root"] + " " + df_copy["scale"]

    grouped = (
        df_copy.groupby(["model", "root_scale"])["overall_pass"]
        .agg(passed="sum", tested="count")
        .reset_index()
    )
    grouped["pass_rate"] = (grouped["passed"] / grouped["tested"] * 100).round(1)
    pivot = grouped.pivot(index="model", columns="root_scale", values="pass_rate")
    pivot = pivot.reindex(_sort_model_names(pivot.index))
    passed = (
        grouped.pivot(index="model", columns="root_scale", values="passed")
        .reindex_like(pivot)
        .fillna(0)
    )
    tested = (
        grouped.pivot(index="model", columns="root_scale", values="tested")
        .reindex_like(pivot)
        .fillna(0)
    )
    counts = [
        [
            [int(passed.iloc[row, col]), int(tested.iloc[row, col])]
            for col in range(len(pivot.columns))
        ]
        for row in range(len(pivot.index))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            text=pivot.values,
            texttemplate="%{text:.1f}%",
            customdata=counts,
            hovertemplate=_rate_hover_template(
                "Model: %{y}<br>Root + scale: %{x}",
                denominator_label="Eligible generations",
                rate_value="%{z:.1f}",
            ),
            colorscale="RdYlGn",
            zmin=0,
            zmax=100,
            colorbar={"title": "Pass %"},
        )
    )
    fig.update_layout(
        title="Pass Rate: Model x Root+Scale",
        xaxis_title="Root + Scale",
        yaxis_title="Model",
        yaxis={"autorange": "reversed"},
    )
    return apply_plotly_theme(fig)


def build_latency_box(df):
    """Build box plot of API latency per model, split by variation.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Box plot figure.
    """
    df = _successful_latency_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    fig = go.Figure()
    models = _sort_model_names(df["model"].unique())

    for model in models:
        mdf = df[df["model"] == model]
        fig.add_trace(
            go.Box(
                y=mdf["api_latency"],
                name=model,
                boxmean=True,
                hovertemplate=(
                    "Model: %{fullData.name}<br>Latency: %{y:.2f}s<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="API Latency Distribution by Model",
        yaxis_title="Latency (seconds)",
        showlegend=False,
    )
    return apply_plotly_theme(fig)


def build_latency_vs_pass(df):
    """Build scatter plot of average latency vs pass rate per model.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Scatter plot figure.
    """
    successful_rows = _successful_latency_rows(df)
    eligible_rows = _eligible_overall_rows(df)
    if successful_rows.empty or eligible_rows.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    latency_stats = (
        successful_rows.groupby("model")
        .agg(
            avg_latency=("api_latency", "mean"),
            latency_count=("api_latency", "count"),
        )
        .reset_index()
    )
    attempt_stats = (
        eligible_rows.groupby("model")
        .agg(
            pass_rate=("overall_pass", "mean"),
            count=("overall_pass", "count"),
        )
        .reset_index()
    )
    stats = latency_stats.merge(attempt_stats, on="model", how="inner")
    stats["pass_rate"] = (stats["pass_rate"] * 100).round(1)
    stats = _sort_by_model(stats)
    x_bounds = _padded_axis_bounds(stats["avg_latency"])

    fig = go.Figure(
        go.Scatter(
            x=stats["avg_latency"],
            y=stats["pass_rate"],
            mode="markers",
            customdata=stats["model"],
            hovertemplate=(
                "Model: %{customdata}<br>Average latency: %{x:.2f}s<br>"
                "Pass rate: %{y:.1f}%<extra></extra>"
            ),
            marker={
                "size": stats["latency_count"] / stats["latency_count"].max() * 30 + 10,
                "color": [
                    MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(stats))
                ],
            },
        )
    )
    _add_scatter_labels(
        fig,
        stats["avg_latency"],
        stats["pass_rate"],
        stats["model"],
        x_bounds=x_bounds,
        plot_width=900,
    )
    fig.update_layout(
        title="Latency vs Pass Rate by Model",
        xaxis_title="Average Latency (seconds)",
        yaxis_title="Pass Rate (%)",
        xaxis={"range": list(x_bounds)},
        yaxis={"range": [0, 105]},
    )
    return apply_plotly_theme(fig)


def build_cost_by_model(df):
    """Build bar chart of total cost by model.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Bar chart figure.
    """
    df = _known_cost_rows(df)
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No reported costs"))

    stats = (
        df.groupby("model")
        .agg(
            total_cost=("cost", "sum"),
            tested=("cost", "count"),
        )
        .reset_index()
    )
    stats["cost_per_gen"] = (stats["total_cost"] / stats["tested"]).round(4)
    stats = _sort_by_model(stats)

    if stats["total_cost"].sum() == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="All costs are $0 (local models)",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Cost Analysis")
        return apply_plotly_theme(fig)

    fig = go.Figure(
        go.Bar(
            x=stats["total_cost"],
            y=stats["model"],
            orientation="h",
            text=[f"${c:.4f}" for c in stats["total_cost"]],
            textposition="auto",
            customdata=stats["cost_per_gen"],
            hovertemplate=(
                "Model: %{y}<br>Total cost: $%{x:.5f}<br>"
                "Cost per generation: $%{customdata:.5f}<extra></extra>"
            ),
            marker_color="#f39c12",
        )
    )
    fig.update_layout(
        title="Total Cost by Model",
        xaxis_title="Total Cost ($)",
        yaxis_title="",
        yaxis={"autorange": "reversed"},
    )
    return apply_plotly_theme(fig)


def build_cost_vs_pass(df):
    """Build scatter plot of cost per generation vs pass rate.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Scatter plot figure.
    """
    known_cost_rows = _known_cost_rows(df)
    eligible_rows = _eligible_overall_rows(df)
    if known_cost_rows.empty or eligible_rows.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No reported costs"))

    cost_stats = (
        known_cost_rows.groupby("model")
        .agg(
            total_cost=("cost", "sum"),
            costed=("cost", "count"),
        )
        .reset_index()
    )
    pass_stats = (
        eligible_rows.groupby("model")
        .agg(pass_rate=("overall_pass", "mean"))
        .reset_index()
    )
    stats = cost_stats.merge(pass_stats, on="model", how="inner")
    if stats.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    if stats["total_cost"].sum() == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="All costs are $0 (local models)",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Cost vs Pass Rate")
        return apply_plotly_theme(fig)

    stats["cost_per_gen"] = stats["total_cost"] / stats["costed"]
    stats["pass_rate"] = (stats["pass_rate"] * 100).round(1)
    stats = _sort_by_model(stats)
    x_bounds = _padded_axis_bounds(stats["cost_per_gen"])

    fig = go.Figure(
        go.Scatter(
            x=stats["cost_per_gen"],
            y=stats["pass_rate"],
            mode="markers",
            customdata=stats["model"],
            hovertemplate=(
                "Model: %{customdata}<br>Cost per generation: $%{x:.5f}<br>"
                "Pass rate: %{y:.1f}%<extra></extra>"
            ),
            marker={
                "size": 15,
                "color": [
                    MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(stats))
                ],
            },
        )
    )
    _add_scatter_labels(
        fig,
        stats["cost_per_gen"],
        stats["pass_rate"],
        stats["model"],
        x_bounds=x_bounds,
        plot_width=520,
    )
    fig.update_layout(
        title="Cost per Generation vs Pass Rate",
        xaxis_title="Cost per Generation ($)",
        yaxis_title="Pass Rate (%)",
        xaxis={"range": list(x_bounds)},
        yaxis={"range": [0, 105]},
    )
    return apply_plotly_theme(fig)


def build_incorrect_pitches_by_model(df):
    """Build bar chart of most common incorrect pitch classes per model.

    Shows note names and counts for pitch classes that appeared incorrectly.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Grouped bar chart figure.
    """
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    # Collect incorrect pitches per model
    model_pitch_counts = defaultdict(lambda: defaultdict(int))
    for _, row in df.iterrows():
        if not row["scale_ran"] or not row["scale_pitches_incorrect"]:
            continue
        model = row["model"]
        for pc in row["scale_pitches_incorrect"]:
            note = pitch_class_to_note(pc)
            model_pitch_counts[model][note] += 1

    if not model_pitch_counts:
        fig = go.Figure()
        fig.add_annotation(
            text="No incorrect pitches found",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Incorrect Pitches by Model")
        return apply_plotly_theme(fig)

    # Build grouped bar chart
    all_notes = sorted(
        {n for counts in model_pitch_counts.values() for n in counts},
        key=lambda n: NOTE_NAMES.index(n) if n in NOTE_NAMES else 99,
    )
    fig = go.Figure()
    for model in _sort_model_names(model_pitch_counts):
        counts = model_pitch_counts[model]
        values = [counts.get(note, 0) for note in all_notes]
        total = sum(values)
        customdata = [
            [
                note_name_to_pitch_class(note),
                round(count / total * 100, 1) if total else 0,
            ]
            for note, count in zip(all_notes, values, strict=False)
        ]
        fig.add_trace(
            go.Bar(
                name=model,
                x=all_notes,
                y=values,
                text=values,
                textposition="auto",
                customdata=customdata,
                hovertemplate=(
                    "Model: %{fullData.name}<br>Note: %{x}<br>"
                    "Pitch class: %{customdata[0]}<br>Occurrences: %{y}<br>"
                    "Share of this model's incorrect pitches: %{customdata[1]:.1f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        title="Most Common Incorrect Pitch Classes by Model",
        xaxis_title="Note Name",
        yaxis_title="Occurrence Count",
    )
    return apply_plotly_theme(fig)


def build_incorrect_intervals_by_model(df):
    """Build bar chart of incorrect intervals relative to prompted root, per model.

    For example, if the test was in C major and the model played Bb, that's a "m7"
    interval. This helps identify systematic errors (e.g. always confusing major/minor 3rds).

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Grouped bar chart figure.
    """
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    model_interval_counts = defaultdict(lambda: defaultdict(int))
    for _, row in df.iterrows():
        if not row["scale_ran"] or not row["scale_pitches_incorrect"]:
            continue
        model = row["model"]
        root_pc = note_name_to_pitch_class(row["root"])
        for pc in row["scale_pitches_incorrect"]:
            interval = pitch_class_to_interval(pc, root_pc)
            model_interval_counts[model][interval] += 1

    if not model_interval_counts:
        fig = go.Figure()
        fig.add_annotation(
            text="No incorrect intervals found",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Incorrect Intervals by Model")
        return apply_plotly_theme(fig)

    # Maintain interval order
    all_intervals = [
        iv
        for iv in INTERVAL_NAMES
        if any(iv in counts for counts in model_interval_counts.values())
    ]

    fig = go.Figure()
    for model in _sort_model_names(model_interval_counts):
        counts = model_interval_counts[model]
        values = [counts.get(interval, 0) for interval in all_intervals]
        total = sum(values)
        customdata = [
            [
                INTERVAL_NAMES.index(interval),
                round(count / total * 100, 1) if total else 0,
            ]
            for interval, count in zip(all_intervals, values, strict=False)
        ]
        fig.add_trace(
            go.Bar(
                name=model,
                x=all_intervals,
                y=values,
                text=values,
                textposition="auto",
                customdata=customdata,
                hovertemplate=(
                    "Model: %{fullData.name}<br>Interval: %{x}<br>"
                    "Semitones from prompted root: %{customdata[0]}<br>Occurrences: %{y}<br>"
                    "Share of this model's incorrect intervals: %{customdata[1]:.1f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        title="Incorrect Intervals Relative to Root (per Model)",
        xaxis_title="Interval",
        yaxis_title="Occurrence Count",
    )
    return apply_plotly_theme(fig)


def build_duration_errors_by_model(df):
    """Build bar chart of incorrect duration types per model.

    Shows what the model generated instead of the requested duration.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Grouped bar chart figure.
    """
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    model_dur_counts = defaultdict(lambda: defaultdict(int))
    for _, row in df.iterrows():
        if not row["duration_ran"] or not row["duration_lengths"]:
            continue
        model = row["model"]
        requested = row["duration_param"]
        for ratio_str, count in row["duration_lengths"].items():
            name = beats_to_duration_name(float(ratio_str))
            label = f"{name} (wanted {requested})"
            model_dur_counts[model][label] += count

    if not model_dur_counts:
        fig = go.Figure()
        fig.add_annotation(
            text="No duration errors found",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Duration Errors by Model")
        return apply_plotly_theme(fig)

    all_labels = sorted(
        {label for counts in model_dur_counts.values() for label in counts}
    )

    fig = go.Figure()
    for model in _sort_model_names(model_dur_counts):
        counts = model_dur_counts[model]
        values = [counts.get(label, 0) for label in all_labels]
        total = sum(values)
        shares = [round(count / total * 100, 1) if total else 0 for count in values]
        fig.add_trace(
            go.Bar(
                name=model,
                x=all_labels,
                y=values,
                text=values,
                textposition="auto",
                customdata=shares,
                hovertemplate=(
                    "Model: %{fullData.name}<br>Duration mismatch: %{x}<br>"
                    "Incorrect notes: %{y}<br>Share of this model's duration errors: "
                    "%{customdata:.1f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        title="Incorrect Durations by Model (Actual vs Requested)",
        xaxis_title="Incorrect Duration (Requested)",
        yaxis_title="Note Count",
    )
    return apply_plotly_theme(fig)


def build_effort_impact_delta(df):
    """Build bar chart showing pass rate delta between lowest and highest effort per base model.

    Only includes models that have multiple effort levels in the data.
    Positive delta = higher effort helped.

    Args:
        df (pd.DataFrame): Filtered results DataFrame (must contain base_model column).

    Returns:
        go.Figure: Delta bar chart figure.
    """
    df = _eligible_overall_rows(df)
    if df.empty or "base_model" not in df.columns:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    # Only rows that have an effort value
    effort_df = df[df["effort"].notna()].copy()
    if effort_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No effort-level data in this run",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Effort Level Impact")
        return apply_plotly_theme(fig)

    # Define a canonical effort ordering so we can identify "lowest" and "highest"
    effort_order = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]

    def effort_rank(e):
        e_lower = str(e).lower()
        return (
            effort_order.index(e_lower)
            if e_lower in effort_order
            else len(effort_order)
        )

    # Per (base_model, effort) pass rate
    stats = (
        effort_df.groupby(["base_model", "effort"])
        .agg(
            pass_rate=("overall_pass", "mean"),
            count=("overall_pass", "count"),
        )
        .reset_index()
    )

    models_with_levels = []
    for base in stats["base_model"].unique():
        model_stats = stats[stats["base_model"] == base].copy()
        if len(model_stats) < 2:
            continue
        model_stats["rank"] = model_stats["effort"].apply(effort_rank)
        model_stats = model_stats.sort_values("rank")
        lowest = model_stats.iloc[0]
        highest = model_stats.iloc[-1]
        delta = (highest["pass_rate"] - lowest["pass_rate"]) * 100
        models_with_levels.append(
            {
                "base_model": base,
                "lowest_effort": lowest["effort"],
                "highest_effort": highest["effort"],
                "lowest_rate": round(lowest["pass_rate"] * 100, 1),
                "highest_rate": round(highest["pass_rate"] * 100, 1),
                "lowest_count": int(lowest["count"]),
                "highest_count": int(highest["count"]),
                "delta": round(delta, 1),
            }
        )

    if not models_with_levels:
        fig = go.Figure()
        fig.add_annotation(
            text="No models with multiple effort levels",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Effort Level Impact")
        return apply_plotly_theme(fig)

    result = pd.DataFrame(models_with_levels).sort_values("delta", ascending=True)
    colors = ["#2ecc71" if d >= 0 else "#e74c3c" for d in result["delta"]]

    fig = go.Figure(
        go.Bar(
            x=result["delta"],
            y=result["base_model"],
            orientation="h",
            text=[
                f"{d:+.1f}pp ({lo}% @ {le} -> {hi}% @ {he})"
                for d, lo, le, hi, he in zip(
                    result["delta"],
                    result["lowest_rate"],
                    result["lowest_effort"],
                    result["highest_rate"],
                    result["highest_effort"],
                    strict=False,
                )
            ],
            textposition="auto",
            customdata=list(
                zip(
                    result["lowest_effort"],
                    result["lowest_rate"],
                    result["lowest_count"],
                    result["highest_effort"],
                    result["highest_rate"],
                    result["highest_count"],
                    strict=False,
                )
            ),
            hovertemplate=(
                "Model: %{y}<br>Delta: %{x:+.1f}pp<br>"
                "Lowest: %{customdata[0]} — %{customdata[1]:.1f}% "
                "(%{customdata[2]} generations)<br>"
                "Highest: %{customdata[3]} — %{customdata[4]:.1f}% "
                "(%{customdata[5]} generations)<extra></extra>"
            ),
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Effort Level Impact (Highest - Lowest Effort)",
        xaxis_title="Pass Rate Delta (pp)",
        yaxis_title="",
    )
    fig.add_vline(x=0, line_dash="dash", line_color=PLOTLY_TEXT, opacity=0.5)
    return apply_plotly_theme(fig)


def build_reasoning_toggle_comparison(df):
    """Build grouped bar chart comparing standard vs reasoning-enabled for legacy toggle models.

    Legacy models are those with use_thinking toggle but no effort levels
    (e.g. claude-opus-4-5, gemini-2.5-pro).

    Args:
        df (pd.DataFrame): Filtered results DataFrame (must contain base_model column).

    Returns:
        go.Figure: Grouped bar chart figure.
    """
    if df.empty or "base_model" not in df.columns:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    # Find legacy toggle models: base_models that have both use_thinking=True and
    # use_thinking=False rows, but NO effort values
    toggle_models = []
    for base in df["base_model"].unique():
        mask = df["base_model"] == base
        subset = df.loc[mask]
        no_effort = subset["effort"].isna().all()
        has_thinking = subset["use_thinking"].any()
        has_standard = not subset["use_thinking"].all()
        if no_effort and has_thinking and has_standard:
            toggle_models.append(base)

    if not toggle_models:
        fig = go.Figure()
        fig.add_annotation(
            text="No toggle-based reasoning models in this run",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Standard vs Reasoning Toggle")
        return apply_plotly_theme(fig)

    toggle_models = sorted(toggle_models)
    std_rates = []
    reas_rates = []
    std_latencies = []
    reas_latencies = []
    std_costs = []
    reas_costs = []
    std_counts = []
    reas_counts = []
    std_passed = []
    reas_passed = []

    for base in toggle_models:
        mask = df["base_model"] == base
        std = df.loc[mask & ~df["use_thinking"]]
        reas = df.loc[mask & df["use_thinking"]]
        std_eligible = _eligible_overall_rows(std)
        reas_eligible = _eligible_overall_rows(reas)
        std_rates.append(
            round(std_eligible["overall_pass"].mean() * 100, 1)
            if not std_eligible.empty
            else 0
        )
        reas_rates.append(
            round(reas_eligible["overall_pass"].mean() * 100, 1)
            if not reas_eligible.empty
            else 0
        )
        std_latencies.append(round(std["api_latency"].mean(), 1) if len(std) > 0 else 0)
        reas_latencies.append(
            round(reas["api_latency"].mean(), 1) if len(reas) > 0 else 0
        )
        std_costs.append(round(std["cost"].mean(), 5) if len(std) > 0 else 0)
        reas_costs.append(round(reas["cost"].mean(), 5) if len(reas) > 0 else 0)
        std_counts.append(len(std_eligible))
        reas_counts.append(len(reas_eligible))
        std_passed.append(int(std_eligible["overall_pass"].sum()))
        reas_passed.append(int(reas_eligible["overall_pass"].sum()))

    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=["Pass Rate (%)", "Avg Latency (s)", "Avg Cost ($)"],
        shared_yaxes=True,
    )

    # Pass Rate
    fig.add_trace(
        go.Bar(
            name="Standard",
            x=std_rates,
            y=toggle_models,
            orientation="h",
            text=[f"{v}%" for v in std_rates],
            textposition="auto",
            customdata=list(zip(std_passed, std_counts, strict=False)),
            hovertemplate=_rate_hover_template(
                "Model: %{y}<br>Mode: Standard",
                rate_value="%{x:.1f}",
                denominator_label="Eligible generations",
            ),
            marker_color="#5dade2",
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Reasoning",
            x=reas_rates,
            y=toggle_models,
            orientation="h",
            text=[f"{v}%" for v in reas_rates],
            textposition="auto",
            customdata=list(zip(reas_passed, reas_counts, strict=False)),
            hovertemplate=_rate_hover_template(
                "Model: %{y}<br>Mode: Reasoning",
                rate_value="%{x:.1f}",
                denominator_label="Eligible generations",
            ),
            marker_color="#f39c12",
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    # Latency
    fig.add_trace(
        go.Bar(
            x=std_latencies,
            y=toggle_models,
            orientation="h",
            text=[f"{v}s" for v in std_latencies],
            textposition="auto",
            customdata=list(zip(std_counts, strict=False)),
            hovertemplate=(
                "Model: %{y}<br>Mode: Standard<br>Average latency: %{x:.1f}s<br>"
                "Generations: %{customdata[0]}<extra></extra>"
            ),
            marker_color="#5dade2",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=reas_latencies,
            y=toggle_models,
            orientation="h",
            text=[f"{v}s" for v in reas_latencies],
            textposition="auto",
            customdata=list(zip(reas_counts, strict=False)),
            hovertemplate=(
                "Model: %{y}<br>Mode: Reasoning<br>Average latency: %{x:.1f}s<br>"
                "Generations: %{customdata[0]}<extra></extra>"
            ),
            marker_color="#f39c12",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    # Cost
    fig.add_trace(
        go.Bar(
            x=std_costs,
            y=toggle_models,
            orientation="h",
            text=[f"${v:.5f}" for v in std_costs],
            textposition="auto",
            customdata=list(zip(std_counts, strict=False)),
            hovertemplate=(
                "Model: %{y}<br>Mode: Standard<br>Average cost: $%{x:.5f}<br>"
                "Generations: %{customdata[0]}<extra></extra>"
            ),
            marker_color="#5dade2",
            showlegend=False,
        ),
        row=1,
        col=3,
    )
    fig.add_trace(
        go.Bar(
            x=reas_costs,
            y=toggle_models,
            orientation="h",
            text=[f"${v:.5f}" for v in reas_costs],
            textposition="auto",
            customdata=list(zip(reas_counts, strict=False)),
            hovertemplate=(
                "Model: %{y}<br>Mode: Reasoning<br>Average cost: $%{x:.5f}<br>"
                "Generations: %{customdata[0]}<extra></extra>"
            ),
            marker_color="#f39c12",
            showlegend=False,
        ),
        row=1,
        col=3,
    )

    fig.update_layout(
        title="Standard vs Reasoning Toggle (Legacy Models)",
        barmode="group",
        height=max(300, len(toggle_models) * 80 + 150),
    )
    return apply_plotly_theme(fig)


def build_reasoning_cost_effectiveness(df):
    """Build scatter plot of cost per generation vs pass rate with effort trajectory lines.

    Each model+effort instance is a point. Points belonging to the same base model
    are connected with a line to show the cost/quality tradeoff as effort increases.

    Args:
        df (pd.DataFrame): Filtered results DataFrame (must contain base_model column).

    Returns:
        go.Figure: Scatter plot figure.
    """
    if df.empty or "base_model" not in df.columns:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    metric_stats = (
        df.groupby(["model", "base_model"])
        .agg(
            total_cost=("cost", "sum"),
            costed=("cost", "count"),
            avg_latency=("api_latency", "mean"),
        )
        .reset_index()
    )
    metric_stats = metric_stats[metric_stats["costed"] > 0]
    eligible_rows = _eligible_overall_rows(df)
    pass_stats = (
        eligible_rows.groupby(["model", "base_model"])
        .agg(
            passed=("overall_pass", "sum"),
            eligible=("overall_pass", "count"),
            pass_rate=("overall_pass", "mean"),
        )
        .reset_index()
    )
    stats = metric_stats.merge(pass_stats, on=["model", "base_model"], how="inner")
    if stats.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    if stats["total_cost"].sum() == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="All costs are $0 (local models)",
            showarrow=False,
            font={"size": 16, "color": PLOTLY_TEXT},
        )
        fig.update_layout(title="Reasoning Cost-Effectiveness")
        return apply_plotly_theme(fig)

    stats["cost_per_gen"] = stats["total_cost"] / stats["costed"]
    stats["pass_rate_pct"] = (stats["pass_rate"] * 100).round(1)
    stats = _sort_by_model(stats)
    x_bounds = _padded_axis_bounds(stats["cost_per_gen"])

    # Assign colors per base_model
    base_models = _sort_model_names(stats["base_model"].unique())
    color_map = {
        bm: MODEL_COLORS[i % len(MODEL_COLORS)] for i, bm in enumerate(base_models)
    }

    fig = go.Figure()

    # Draw trajectory lines connecting effort levels of the same base model
    for base in base_models:
        bm_stats = stats[stats["base_model"] == base].copy()
        if len(bm_stats) > 1:
            bm_stats = _sort_by_model(bm_stats)
            fig.add_trace(
                go.Scatter(
                    x=bm_stats["cost_per_gen"],
                    y=bm_stats["pass_rate_pct"],
                    mode="lines",
                    line={"color": color_map[base], "width": 1.5, "dash": "dot"},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    # Draw scatter points
    for base in base_models:
        bm_stats = stats[stats["base_model"] == base]
        fig.add_trace(
            go.Scatter(
                x=bm_stats["cost_per_gen"],
                y=bm_stats["pass_rate_pct"],
                mode="markers",
                name=base,
                customdata=list(
                    zip(
                        bm_stats["model"],
                        bm_stats["passed"].astype(int),
                        bm_stats["eligible"].astype(int),
                        bm_stats["costed"].astype(int),
                        strict=False,
                    )
                ),
                hovertemplate=(
                    "Model: %{customdata[0]}<br>Cost per generation: $%{x:.5f}<br>"
                    "Pass rate: %{y:.1f}%<br>Passed: %{customdata[1]}<br>"
                    "Eligible generations: %{customdata[2]}<br>"
                    "Costed generations: %{customdata[3]}<extra></extra>"
                ),
                marker={"size": 12, "color": color_map[base]},
            )
        )

    _add_scatter_labels(
        fig,
        stats["cost_per_gen"],
        stats["pass_rate_pct"],
        stats["model"],
        x_bounds=x_bounds,
        plot_width=850,
    )
    fig.update_layout(
        title="Reasoning Cost-Effectiveness (Cost per Generation vs Pass Rate)",
        xaxis_title="Cost per Generation ($)",
        yaxis_title="Pass Rate (%)",
        xaxis={"range": list(x_bounds)},
        yaxis={"range": [0, 105]},
    )
    return apply_plotly_theme(fig)


def build_failure_rate_by_model(df):
    """Build bar chart of generation failure rate (errors) per model.

    Args:
        df (pd.DataFrame): Filtered results DataFrame.

    Returns:
        go.Figure: Bar chart figure.
    """
    if df.empty:
        return apply_plotly_theme(go.Figure().update_layout(title="No data"))

    stats = (
        df.groupby("model")
        .agg(
            total=("has_error", "count"),
            errors=("has_error", "sum"),
        )
        .reset_index()
    )
    stats["error_rate"] = (stats["errors"] / stats["total"] * 100).round(1)
    stats = _sort_by_model(stats)
    labels, counts = _rate_labels_and_counts(
        stats["error_rate"], stats["errors"], stats["total"]
    )

    fig = go.Figure(
        go.Bar(
            x=stats["error_rate"],
            y=stats["model"],
            orientation="h",
            text=labels,
            textposition="auto",
            customdata=counts,
            hovertemplate=_rate_hover_template(
                "Model: %{y}",
                rate_label="Failure rate",
                numerator_label="Errors",
                denominator_label="Generations",
                rate_value="%{x:.1f}",
            ),
            marker_color="#e74c3c",
        )
    )
    fig.update_layout(
        title="Generation Failure Rate by Model",
        xaxis_title="Failure Rate (%)",
        yaxis_title="",
        xaxis={"range": [0, max(stats["error_rate"].max() * 1.2, 10)]},
        yaxis={"autorange": "reversed"},
    )
    return apply_plotly_theme(fig)


def make_metric_card(title, value, subtitle="", color="#5dade2"):
    """Create a Bootstrap-styled metric card.

    Args:
        title (str): Card title.
        value (str): Main value to display.
        subtitle (str): Optional subtitle text.
        color (str): Accent color for the value.

    Returns:
        dbc.Card: Dash Bootstrap card component.
    """
    subtitles = subtitle if isinstance(subtitle, (list, tuple)) else [subtitle]

    return dbc.Card(
        dbc.CardBody(
            [
                html.P(
                    title,
                    className="card-title mb-1",
                    style={
                        "color": "#999",
                        "fontSize": "0.85rem",
                        "textTransform": "uppercase",
                    },
                ),
                html.H3(
                    value,
                    className="mb-0",
                    style={"color": color, "fontWeight": "bold"},
                ),
                *[
                    html.Small(line, style={"color": "#999", "display": "block"})
                    for line in subtitles
                    if line
                ],
            ]
        ),
        style={
            "backgroundColor": PLOTLY_CARD_BG,
            "border": f"1px solid {PLOTLY_ACCENT}",
            "borderRadius": "8px",
        },
        className="h-100",
    )


def build_filter_bar(df):
    """Build the global controls used by every tab."""
    controls = []
    for name, label, column, width in (
        ("models", "Models", "model", 3),
        ("roots", "Root Notes", "root", 2),
        ("scales", "Scale Type", "scale", 2),
        ("variations", "Variation", "variation", 2),
        ("cases", "Case", "case_name", 2),
    ):
        values = df[column].unique() if not df.empty else []
        values = _sort_model_names(values) if column == "model" else sorted(values)
        controls.append(
            dbc.Col(
                [
                    html.Label(
                        label, style={"color": PLOTLY_TEXT, "fontSize": "0.8rem"}
                    ),
                    dcc.Dropdown(
                        id=f"filter-{name}",
                        options=[
                            {
                                "label": v.replace("_", " ").title()
                                if column in {"variation", "scale"}
                                else v,
                                "value": v,
                            }
                            for v in values
                        ],
                        value=values,
                        multi=True,
                        style={"backgroundColor": PLOTLY_CARD_BG, "color": "#000"},
                    ),
                ],
                md=width,
            )
        )
    controls.append(
        dbc.Col(
            dbc.Button(
                "Export Full Run",
                id="export-btn",
                color="secondary",
                size="sm",
                className="w-100",
            ),
            md=1,
            className="align-self-end",
        )
    )
    return dbc.Row(controls, className="mb-3 g-2")


_VIEW_STYLE = """
.chord-view { position:relative; container-type:inline-size; }
.chord-switch {
    position:absolute; z-index:2; right:0; top:9px; display:flex;
    padding:3px; gap:3px; background:#111226; border:1px solid #373853;
    border-radius:10px; font:13px/18px 'Segoe UI',sans-serif;
}
.chord-switch label {
    position:relative; margin:0; cursor:pointer; padding:7px 13px;
    border-radius:7px; color:#bcc4de; transition:background-color .15s,color .15s;
}
.chord-switch input { position:absolute; opacity:0; inset:0; cursor:pointer; width:100%; }
.chord-view .chord-switch label:hover { background:#252940; color:white; }
.chord-view .chord-switch label:has(input:checked) {
    background:#254d52; color:#a0f4e5; box-shadow:inset 0 0 0 1px #38716f;
}
.chord-switch label:has(:focus-visible) { outline:2px solid #a0f4e5; }
@container (max-width: 740px) {
    .chord-switch { position:static; width:fit-content; margin-left:auto; flex-wrap:wrap; }
    .chord-switch label { padding:6px 8px; }
}
"""


def _view_options(name, fig):
    if name in {"chord_cases", "chord_progression"} and len(fig.data) > 1:
        return [trace.name for trace in fig.data]
    return []


def _chord_panel(name, fig):
    config = {"displayModeBar": False}
    options = _view_options(name, fig)
    if not options:
        return dcc.Graph(figure=fig, config=config)
    return html.Div(
        [
            dcc.RadioItems(
                id={"type": "chord-switch", "chart": name},
                options=options,
                value=options[0],
                className="chord-switch",
            ),
            dcc.Graph(
                id={"type": "chord-view", "chart": name}, figure=fig, config=config
            ),
        ],
        className="chord-view",
        role="group",
        **{"aria-label": fig.layout.title.text},
    )


def _chart_html(name, fig, *, standalone=False):
    options = _view_options(name, fig)
    if standalone and not options:
        return fig.to_html(include_plotlyjs="cdn")
    markup = fig.to_html(
        include_plotlyjs=standalone,
        full_html=False,
        div_id=f"chart-{name}",
    )
    if options:
        controls = "".join(
            f'<label><input type="radio" name="{name}" value="{i}"'
            f"{' checked' if i == 0 else ''}>{escape(label)}</label>"
            for i, label in enumerate(options)
        )
        markup = f"""<div class="chord-view">
<div class="chord-switch" role="radiogroup" aria-label="{escape(fig.layout.title.text)}">
{controls}</div>{markup}</div>
<script>
document.getElementById('chart-{name}').closest('.chord-view')
    .querySelector('.chord-switch').onchange = event => {{
        const graph = document.getElementById('chart-{name}');
        const index = Number(event.target.value);
        Plotly.update(graph, {{visible: graph.data.map((_, i) => i === index)}},
            {{height: graph.data[index].meta.height, 'yaxis.autorange': 'reversed',
              'xaxis.autorange': true}});
    }};
</script>"""
    if standalone:
        return (
            f'<!doctype html><meta charset="utf-8"><style>{_VIEW_STYLE}</style>{markup}'
        )
    return markup


def create_app(run_path):
    """Create and configure the Dash application.

    The Reasoning tab is only included when the run's config enables it.

    Args:
        run_path (str): Path to the evaluation run directory.

    Returns:
        dash.Dash: Configured Dash application.
    """
    df, config, summary = load_run(run_path)

    if df.empty:
        print(f"No results found in {run_path}")
        sys.exit(1)

    run_name = config.get("run_name", Path(run_path).name)
    timestamp = config.get("timestamp", "")
    totals = summary.get("totals", {})
    has_reasoning = config.get("test_reasoning", False)
    has_chords = chord_mask(df).any()

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        title=f"Conductor Eval: {run_name}",
    )

    # Build tab list conditionally based on run feature flags
    tab_list = [
        # ── Tab 1: Overview ──
        dbc.Tab(
            label="Overview",
            tab_id="tab-overview",
            children=[
                html.Div(id="tab-overview-content", className="mt-3"),
            ],
        ),
        # ── Tab 2: Model Performance ──
        dbc.Tab(
            label="Model Performance",
            tab_id="tab-model",
            children=[
                html.Div(id="tab-model-content", className="mt-3"),
            ],
        ),
        # ── Tab 3: Root & Scale ──
        dbc.Tab(
            label="Root & Scale",
            tab_id="tab-root-scale",
            children=[
                html.Div(id="tab-root-scale-content", className="mt-3"),
            ],
        ),
    ]

    if has_chords:
        tab_list.append(
            dbc.Tab(
                label="Chord Analysis",
                tab_id="tab-chords",
                children=[html.Div(id="tab-chords-content", className="mt-3")],
            )
        )

    tab_list.extend(
        [
            # ── Latency ──
            dbc.Tab(
                label="Latency",
                tab_id="tab-latency",
                children=[
                    html.Div(id="tab-latency-content", className="mt-3"),
                ],
            ),
            # ── Cost ──
            dbc.Tab(
                label="Cost",
                tab_id="tab-cost",
                children=[
                    html.Div(id="tab-cost-content", className="mt-3"),
                ],
            ),
        ]
    )

    if has_reasoning:
        tab_list.append(
            dbc.Tab(
                label="Reasoning",
                tab_id="tab-reasoning",
                children=[
                    html.Div(id="tab-reasoning-content", className="mt-3"),
                ],
            ),
        )

    tab_list.append(
        # ── Error Patterns (always last) ──
        dbc.Tab(
            label="Error Patterns",
            tab_id="tab-errors",
            children=[
                html.Div(id="tab-errors-content", className="mt-3"),
            ],
        ),
    )

    app.layout = dbc.Container(
        [
            # Header
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.H2(
                                f"Conductor Evaluation: {run_name}",
                                style={"color": PLOTLY_TEXT, "fontWeight": "bold"},
                            ),
                            html.P(
                                f"Run: {timestamp}  |  Generations: {len(df)}  |  "
                                f"Models: {df['model'].nunique()}  |  "
                                f"Roots: {df['root'].nunique()}  |  "
                                f"Cases: {df['case_name'].nunique()}",
                                style={"color": "#999"},
                            ),
                        ]
                    ),
                ],
                className="mb-3 mt-3",
            ),
            # Global filters
            build_filter_bar(df),
            # Export status
            html.Div(id="export-status", className="mb-2"),
            # Tabs (conditionally built)
            dbc.Tabs(tab_list, id="tabs", active_tab="tab-overview", className="mb-3"),
        ],
        fluid=True,
        style={"backgroundColor": PLOTLY_BG, "minHeight": "100vh", "padding": "20px"},
    )

    # ── Callbacks ──

    filter_inputs = [
        Input(f"filter-{name}", "value")
        for name in ("models", "roots", "scales", "variations", "cases")
    ]

    if has_chords:
        app.index_string = app.index_string.replace(
            "</head>", f"<style>{_VIEW_STYLE}</style></head>"
        )
        app.clientside_callback(
            """function(view, figure) {
                const data = figure.data.map(t => ({...t, visible: t.name === view}));
                const height = data.find(t => t.visible).meta.height;
                return {...figure, data, layout: {...figure.layout, height}};
            }""",
            Output({"type": "chord-view", "chart": MATCH}, "figure"),
            Input({"type": "chord-switch", "chart": MATCH}, "value"),
            State({"type": "chord-view", "chart": MATCH}, "figure"),
            prevent_initial_call=True,
        )

        @app.callback(Output("tab-chords-content", "children"), filter_inputs)
        def update_chords(models, roots, scales, variations, cases):
            filtered = apply_filters(df, models, roots, scales, variations, cases)
            figures = build_chord_figures(filtered)
            if not figures:
                return html.P(
                    "No chord cases match current filters.",
                    style={"color": PLOTLY_TEXT},
                )
            details = figures.pop("chord_diagnostics", None)
            panels = [_chord_panel(name, fig) for name, fig in figures.items()]
            if "chord_progression" not in figures:
                panels.append(html.P("No eligible chord progression positions."))
            if details is not None:
                panels.append(
                    html.Details(
                        [
                            html.Summary(
                                "Check results and overlapping failures",
                                className="py-2",
                            ),
                            dcc.Graph(figure=details, config={"displayModeBar": False}),
                        ]
                    )
                )
            return html.Div(panels, className="pt-2")

    @app.callback(
        Output("tab-overview-content", "children"),
        filter_inputs,
    )
    def update_overview(models, roots, scales, variations, cases):
        filtered = apply_filters(df, models, roots, scales, variations, cases)
        if filtered.empty:
            return html.P(
                "No data matches current filters.", style={"color": PLOTLY_TEXT}
            )

        total = len(filtered)
        eligible = _eligible_overall_rows(filtered)
        passed = int(eligible["overall_pass"].sum())
        statuses = filtered["overall_status"]
        ineligible = int((statuses == "ineligible").sum())
        failed_gen = int((statuses == "generation_error").sum())
        rate_limited = int((statuses == "rate_limited").sum())
        check_errors = int((statuses == "check_error").sum())
        pass_rate_value, eligible_summary, exception_summary, pass_rate_color = (
            _format_pass_rate_summary(
                passed,
                len(eligible),
                [
                    ("ineligible", ineligible),
                    ("generation_error", failed_gen),
                    ("rate_limited", rate_limited),
                    ("check_error", check_errors),
                ],
            )
        )
        total_cost = filtered["cost"].sum()
        known_costs = int(filtered["cost"].notna().sum())
        avg_latency = filtered["api_latency"].mean()

        # Best / worst model
        model_rates = (
            eligible.groupby("model")["overall_pass"]
            .mean()
            .sort_values(ascending=False)
        )
        best_model = (
            f"{model_rates.index[0]} ({model_rates.iloc[0] * 100:.1f}%)"
            if len(model_rates) > 0
            else "N/A"
        )
        worst_model = (
            f"{model_rates.index[-1]} ({model_rates.iloc[-1] * 100:.1f}%)"
            if len(model_rates) > 1
            else "N/A"
        )

        return html.Div(
            [
                # Metric cards row
                dbc.Row(
                    [
                        dbc.Col(
                            make_metric_card("Total Generations", str(total)), md=2
                        ),
                        dbc.Col(
                            make_metric_card(
                                "Pass Rate",
                                pass_rate_value,
                                [eligible_summary, exception_summary],
                                color=pass_rate_color,
                            ),
                            md=2,
                        ),
                        dbc.Col(
                            make_metric_card("Best Model", best_model, color="#2ecc71"),
                            md=2,
                        ),
                        dbc.Col(
                            make_metric_card(
                                "Worst Model", worst_model, color="#e74c3c"
                            ),
                            md=2,
                        ),
                        dbc.Col(
                            make_metric_card(
                                "Total Reported Cost",
                                f"${total_cost:.4f}",
                                f"{known_costs}/{total} costs reported",
                            ),
                            md=2,
                        ),
                        dbc.Col(
                            make_metric_card(
                                "Avg Successful Latency",
                                f"{avg_latency:.1f}s"
                                if pd.notna(avg_latency)
                                else "N/A",
                            ),
                            md=2,
                        ),
                    ],
                    className="mb-4 g-2",
                ),
                # Main chart
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(figure=build_pass_rate_by_model(filtered)), md=12
                        ),
                    ]
                ),
            ]
        )

    @app.callback(
        Output("tab-model-content", "children"),
        filter_inputs,
    )
    def update_model(models, roots, scales, variations, cases):
        filtered = apply_filters(df, models, roots, scales, variations, cases)
        if filtered.empty:
            return html.P(
                "No data matches current filters.", style={"color": PLOTLY_TEXT}
            )

        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(
                                figure=build_duration_adherence_by_model(filtered)
                            ),
                            md=6,
                        ),
                        dbc.Col(
                            dcc.Graph(figure=build_major_vs_minor_by_model(filtered)),
                            md=6,
                        ),
                    ],
                    className="mb-3",
                ),
                dcc.Graph(
                    figure=build_texture_performance_by_model(filtered),
                    className="mb-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(figure=build_model_root_heatmap(filtered)), md=12
                        ),
                    ]
                ),
            ]
        )

    @app.callback(
        Output("tab-root-scale-content", "children"),
        filter_inputs,
    )
    def update_root_scale(models, roots, scales, variations, cases):
        filtered = apply_filters(df, models, roots, scales, variations, cases)
        if filtered.empty:
            return html.P(
                "No data matches current filters.", style={"color": PLOTLY_TEXT}
            )

        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(figure=build_root_pass_rate(filtered)), md=6),
                        dbc.Col(
                            dcc.Graph(figure=build_root_scale_grouped(filtered)), md=6
                        ),
                    ],
                    className="mb-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(figure=build_root_scale_heatmap(filtered)), md=12
                        ),
                    ]
                ),
            ]
        )

    @app.callback(
        Output("tab-latency-content", "children"),
        filter_inputs,
    )
    def update_latency(models, roots, scales, variations, cases):
        filtered = apply_filters(df, models, roots, scales, variations, cases)
        if filtered.empty:
            return html.P(
                "No data matches current filters.", style={"color": PLOTLY_TEXT}
            )

        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(figure=build_latency_box(filtered)), md=12),
                    ],
                    className="mb-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(figure=build_latency_vs_pass(filtered)), md=12
                        ),
                    ]
                ),
            ]
        )

    @app.callback(
        Output("tab-cost-content", "children"),
        filter_inputs,
    )
    def update_cost(models, roots, scales, variations, cases):
        filtered = apply_filters(df, models, roots, scales, variations, cases)
        if filtered.empty:
            return html.P(
                "No data matches current filters.", style={"color": PLOTLY_TEXT}
            )

        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(figure=build_cost_by_model(filtered)), md=6),
                        dbc.Col(dcc.Graph(figure=build_cost_vs_pass(filtered)), md=6),
                    ]
                ),
            ]
        )

    # ── Reasoning callback (only registered when reasoning was tested) ──
    if has_reasoning:

        @app.callback(
            Output("tab-reasoning-content", "children"),
            filter_inputs,
        )
        def update_reasoning(models, roots, scales, variations, cases):
            filtered = apply_filters(df, models, roots, scales, variations, cases)
            if filtered.empty:
                return html.P(
                    "No data matches current filters.", style={"color": PLOTLY_TEXT}
                )

            # Summary cards for reasoning impact
            effort_rows = filtered[filtered["effort"].notna()]
            toggle_rows = filtered[
                filtered["effort"].isna()
                & filtered["base_model"].isin(
                    [
                        bm
                        for bm in filtered["base_model"].unique()
                        if not filtered.loc[
                            filtered["base_model"] == bm, "use_thinking"
                        ].all()
                        and filtered.loc[
                            filtered["base_model"] == bm, "use_thinking"
                        ].any()
                        and filtered.loc[filtered["base_model"] == bm, "effort"]
                        .isna()
                        .all()
                    ]
                )
            ]
            n_effort_models = (
                effort_rows["base_model"].nunique() if not effort_rows.empty else 0
            )
            n_toggle_models = (
                toggle_rows["base_model"].nunique() if not toggle_rows.empty else 0
            )
            avg_pass_rate = _overall_pass_rate_percent(filtered)

            cards = dbc.Row(
                [
                    dbc.Col(
                        make_metric_card(
                            "Effort-Based Models",
                            str(n_effort_models),
                            "Models with effort level options",
                        ),
                        md=3,
                    ),
                    dbc.Col(
                        make_metric_card(
                            "Toggle-Based Models",
                            str(n_toggle_models),
                            "Legacy models with on/off reasoning",
                        ),
                        md=3,
                    ),
                    dbc.Col(
                        make_metric_card(
                            "Total Instances",
                            str(filtered["model"].nunique()),
                            "Unique model + effort combinations",
                        ),
                        md=3,
                    ),
                    dbc.Col(
                        make_metric_card(
                            "Avg Pass Rate",
                            f"{avg_pass_rate:.1f}%",
                        ),
                        md=3,
                    ),
                ],
                className="mb-4 g-2",
            )

            rows = [cards]

            # Effort impact delta chart
            rows.append(
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(figure=build_effort_impact_delta(filtered)), md=12
                        ),
                    ],
                    className="mb-3",
                )
            )

            # Toggle comparison chart
            rows.append(
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(
                                figure=build_reasoning_toggle_comparison(filtered)
                            ),
                            md=12,
                        ),
                    ],
                    className="mb-3",
                )
            )

            # Cost-effectiveness scatter
            rows.append(
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(
                                figure=build_reasoning_cost_effectiveness(filtered)
                            ),
                            md=12,
                        ),
                    ]
                )
            )

            return html.Div(rows)

    @app.callback(
        Output("tab-errors-content", "children"),
        filter_inputs,
    )
    def update_errors(models, roots, scales, variations, cases):
        filtered = apply_filters(df, models, roots, scales, variations, cases)
        if filtered.empty:
            return html.P(
                "No data matches current filters.", style={"color": PLOTLY_TEXT}
            )

        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(figure=build_failure_rate_by_model(filtered)),
                            md=12,
                        ),
                    ],
                    className="mb-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(
                                figure=build_incorrect_pitches_by_model(filtered)
                            ),
                            md=6,
                        ),
                        dbc.Col(
                            dcc.Graph(
                                figure=build_incorrect_intervals_by_model(filtered)
                            ),
                            md=6,
                        ),
                    ],
                    className="mb-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dcc.Graph(figure=build_duration_errors_by_model(filtered)),
                            md=12,
                        ),
                    ]
                ),
            ]
        )

    @app.callback(
        Output("export-status", "children"),
        Input("export-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def export_dashboard(n_clicks):
        if not n_clicks:
            return ""

        export_dir = Path(run_path) / "analysis"
        export_dir.mkdir(exist_ok=True)

        # Build all figures with the full (unfiltered) dataset
        figures = {
            "pass_rate_by_model": build_pass_rate_by_model(df),
            "duration_adherence": build_duration_adherence_by_model(df),
            "texture_performance": build_texture_performance_by_model(df),
            **build_chord_figures(df),
            "model_root_heatmap": build_model_root_heatmap(df),
            "major_vs_minor": build_major_vs_minor_by_model(df),
            "root_pass_rate": build_root_pass_rate(df),
            "root_scale_grouped": build_root_scale_grouped(df),
            "root_scale_heatmap": build_root_scale_heatmap(df),
            "latency_box": build_latency_box(df),
            "latency_vs_pass": build_latency_vs_pass(df),
            "cost_by_model": build_cost_by_model(df),
            "cost_vs_pass": build_cost_vs_pass(df),
            "failure_rate": build_failure_rate_by_model(df),
            "incorrect_pitches": build_incorrect_pitches_by_model(df),
            "incorrect_intervals": build_incorrect_intervals_by_model(df),
            "duration_errors": build_duration_errors_by_model(df),
        }

        if has_reasoning:
            figures["effort_impact_delta"] = build_effort_impact_delta(df)
            figures["reasoning_toggle"] = build_reasoning_toggle_comparison(df)
            figures["reasoning_cost_effectiveness"] = (
                build_reasoning_cost_effectiveness(df)
            )

        # Save individual charts
        for name, fig in figures.items():
            (export_dir / f"{name}.html").write_text(
                _chart_html(name, fig, standalone=True), encoding="utf-8"
            )

        # Build combined dashboard HTML
        combined_html = _build_combined_html(figures, run_name, timestamp, totals, df)
        combined_path = export_dir / "dashboard.html"
        with combined_path.open("w", encoding="utf-8") as f:
            f.write(combined_html)

        return dbc.Alert(
            f"Dashboard exported to {export_dir}/  ({len(figures)} charts + dashboard.html)",
            color="success",
            dismissable=True,
            duration=5000,
        )

    return app


def _build_combined_html(figures, run_name, timestamp, totals, df):
    """Build a single self-contained HTML page with all charts.

    Args:
        figures (dict): Dictionary of name -> go.Figure.
        run_name (str): Run name for the header.
        timestamp (str): Run timestamp.
        totals (dict): Summary totals dict.
        df (pd.DataFrame): Full results DataFrame.

    Returns:
        str: Complete HTML string.
    """
    total = len(df)
    eligible = _eligible_overall_rows(df)
    passed = int(eligible["overall_pass"].sum())
    statuses = df["overall_status"]
    validation_failed = int((statuses == "failed").sum())
    ineligible = int((statuses == "ineligible").sum())
    generation_errors = int((statuses == "generation_error").sum())
    rate_limited = int((statuses == "rate_limited").sum())
    check_errors = int((statuses == "check_error").sum())
    pass_rate_value, eligible_summary, exception_summary, pass_rate_color = (
        _format_pass_rate_summary(
            passed,
            len(eligible),
            [
                ("ineligible", ineligible),
                ("generation_error", generation_errors),
                ("rate_limited", rate_limited),
                ("check_error", check_errors),
            ],
        )
    )
    total_reported_cost = df["cost"].sum()
    known_costs = int(df["cost"].notna().sum())
    escaped_run_name = escape(str(run_name))
    escaped_timestamp = escape(str(timestamp))

    chart_divs = []
    for name, fig in figures.items():
        title = name.replace("_", " ").title()
        div_html = _chart_html(name, fig)
        chart_divs.append(
            f'<div class="chart-section"><h3>{title}</h3>{div_html}</div>'
        )

    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Conductor Eval Dashboard: {escaped_run_name}</title>
    <script>{get_plotlyjs()}</script>
    <style>
        {_VIEW_STYLE}
        body {{ background-color: {PLOTLY_BG}; color: {PLOTLY_TEXT}; font-family: 'Segoe UI', sans-serif; margin: 0; padding: 20px; }}
        h1 {{ color: #5dade2; }}
        h3 {{ color: #999; border-bottom: 1px solid {PLOTLY_ACCENT}; padding-bottom: 8px; }}
        .stats {{ display: flex; gap: 20px; margin-bottom: 30px; flex-wrap: wrap; }}
        .stat-card {{ background: {PLOTLY_CARD_BG}; border: 1px solid {PLOTLY_ACCENT}; border-radius: 8px; padding: 15px 20px; min-width: 150px; }}
        .stat-card .label {{ color: #999; font-size: 0.8rem; text-transform: uppercase; }}
        .stat-card .value {{ font-size: 1.5rem; font-weight: bold; color: #5dade2; }}
        .chart-section {{ margin-bottom: 40px; }}
    </style>
</head>
<body>
    <h1>Conductor Evaluation Dashboard: {escaped_run_name}</h1>
    <p style="color: #666">Run: {escaped_timestamp} | {total} generations | {len(df["model"].unique())} models</p>
    <div class="stats">
        <div class="stat-card"><div class="label">Total</div><div class="value">{total}</div></div>
        <div class="stat-card"><div class="label">Pass Rate</div><div class="value" style="color: {pass_rate_color}">{pass_rate_value}</div><div class="label">{eligible_summary}</div><div class="label">{exception_summary}</div></div>
        <div class="stat-card"><div class="label">Outcomes</div><div class="value">{passed} / {validation_failed}</div><div class="label">passed / failed</div><div class="label">{ineligible} ineligible / {generation_errors} generation errors / {rate_limited} rate limited / {check_errors} check errors</div></div>
        <div class="stat-card"><div class="label">Total Reported Cost</div><div class="value">${total_reported_cost:.4f}</div><div class="label">{known_costs}/{total} costs reported</div></div>
    </div>
    {"".join(chart_divs)}
</body>
</html>"""


def main():
    """Entry point. Parses CLI args or prompts for run selection, then launches the dashboard."""
    if len(sys.argv) > 1:
        run_path = Path(sys.argv[1])
        # Support both full path and just run name
        if not run_path.is_dir():
            # Try the evaluator's default output directory.
            candidate = get_evaluations_dir() / run_path
            if candidate.is_dir():
                run_path = candidate
            else:
                print(f"Run directory not found: {run_path}")
                sys.exit(1)
    else:
        run_path = select_run_interactive()

    run_path = str(run_path)
    print(f"\nLoading evaluation run: {run_path}")

    app = create_app(run_path)

    print("\nStarting dashboard at http://127.0.0.1:8050/")
    print("Press Ctrl+C to stop.\n")
    app.run(debug=False, port=8050)


if __name__ == "__main__":
    main()
