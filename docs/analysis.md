# Analysis

The optional Plotly Dash dashboard reads saved evaluation runs; it does not
perform generation. 

> **Reminder: **Install the dashboard extra before launching it.

## Launch the Dashboard

To trigger an interactive run selection:
```powershell
uv run --locked --all-extras python -m conductor_eval.analysis
```

To kickoff with a direct path to a run:
```powershell
uv run --locked --all-extras python -m conductor_eval.analysis "$HOME\.conductor\eval\evaluations\20260210_224954_arpeggiator_local"
```
Pip users can run the same module with `.\.venv\Scripts\python.exe` 
instead of the `uv run ... python` prefix.

The dashboard opens at [http://127.0.0.1:8050/](http://127.0.0.1:8050/). 

## Dashboard

### Global Filters

A filter bar at the top of every page lets you narrow results by:

- **Case** selects named cases across the run
- **Models** -- Select which models to include
- **Root Notes** -- Filter by root note (e.g. C, F#, Eb)
- **Scale Type** -- Major, minor, or both
- **Variation** -- Standard and reasoning effort levels

All charts update in real time when filters change.

### Dashboard Tabs

#### Overview
- Metric cards: total generations, pass rate, best/worst model, total cost, average latency
- Overall pass rate by model (horizontal bar chart)

#### Model Performance
- Per-test breakdown: scale vs duration vs overall pass rate per model
- Major vs minor pass rate comparison per model
- Model x scale heatmap
- Model x root heatmap

#### Root & Scale
- Pass rate by root note
- Major vs minor pass rate per root note
- Full model x root+scale heatmap

#### Latency
- Latency distribution box plots per model
- Latency vs pass rate scatter plot

#### Cost
- Total cost by model
- Cost per generation vs pass rate scatter plot

#### Reasoning *(only shown when `test_reasoning=True`)*
- Effort impact delta: pass rate change across effort levels per model
- Reasoning toggle comparison: pass rate with thinking on vs off for toggle-based models
- Reasoning cost-effectiveness: cost vs pass rate scatter colored by effort level

#### Error Patterns
- Generation failure rate (API/conversion errors) per model
- Most common incorrect pitch classes by model (as note names)
- Incorrect intervals relative to prompted root per model (e.g. m3, P5 -- helps identify systematic confusions)
- Incorrect durations by model showing actual vs requested duration

#### Chord Analysis

This tab appears when at least one case in the run selects progression,
harmonic rhythm, event positions, spans, release or roll. Polyphony alone
does not qualify. If the global filters exclude every chord case, the tab
stays visible and shows an empty state.

1. **Strict pass rate** counts loops passing every selected check, including
   scale and any non-chord checks, divided by passed plus failed loops.
2. **Chord accuracy** counts correct positions divided by eligible positions
   from progression checks. Every position has equal weight. A loop can score
   3/4 here while failing overall. Without eligible progression checks there
   is no accuracy denominator.

The summary table compares models and reasoning settings. A missing-tone
entry of **6 in 3/8** means six tones were missing across three of eight
positions. **N/A** means there was no eligible evidence.

- **Sequence** shows each case in order. Hover over a single observation for
  expected and actual notes. Repeated observations show correct/eligible counts.
- Use the selector beside **Progression** to switch to **Position** for
  absolute positions across cases, or **Roman numeral** for degree and
  chord quality. The selected view is highlighted in teal. Use the arrow
  keys to switch views when the selector has focus.
- With multiple cases, switch **Case comparison** between strict loop pass
  rate and chord accuracy. Blank cells have no eligible results.
- When there are tone errors, the chart shows missing tones to the left
  and extra tones to the right. Expand **Check results and overlapping
  failures** for per-check eligibility and affected attempts.

Missing and extra tones have separate totals and affected-position rates.
Two missing tones in a single position add two to the missing total and one
to the affected-position count. Failure categories count each loop at most
once per category. A loop can have both timing and pitch errors, so counts
can overlap. Generation errors, check errors and incomplete evidence also
appear separately.

## Exporting

Click **Export Full Run** to save all charts as individual HTML files plus a combined `dashboard.html` to `<evaluations-dir>/<run>/analysis/`.

Both the combined report and individual charts cover the **full selected
run**, regardless of active dashboard filters. They include applicable chord
diagnostics and reasoning comparisons. Filters affect only the live view.

The combined report and both switchable chord charts include Plotly and
work offline. Other individual charts load Plotly from a CDN and need
internet access. None require a running Dash server.
