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

This tab appears when a case includes a chord check. Polyphony alone
doesn't qualify.

- **Strict loops** shows how many [eligible loops](evaluation.md#overall-pass)
  passed every selected check, including scale.
- **Correct chords** counts each eligible progression position equally.
  A loop can get 3/4 chords right and still fail overall.
- **Missing tones** and **Extra tones** show totals and affected positions.
  For example, **6 in 3/8** means six tones across three of eight positions.

In **Sequence**, hover over a single observation for expected and actual
notes. Switch to **Position** to compare, for example, the first chord
across cases, or **Roman numeral** to group by scale degree and chord quality.

**Case comparison** shows strict loop scores or chord accuracy by case.
Blank cells and **N/A** mean no eligible results. Expand **Check results
and overlapping failures** to see which checks failed. Each loop counts
once per failure category and can appear in several.

## Exporting

Click **Export Full Run** to save all charts as individual HTML files plus a combined `dashboard.html` to `<evaluations-dir>/<run>/analysis/`.

Both the combined report and individual charts cover the **full selected
run**, regardless of active dashboard filters. They include applicable chord
diagnostics and reasoning comparisons. Filters affect only the live view.

The combined report and both switchable chord charts include Plotly and
work offline. Other individual charts load Plotly from a CDN and need
internet access. None require a running Dash server.
