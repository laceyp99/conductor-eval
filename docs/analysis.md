# Analysis

The optional Plotly Dash dashboard reads saved evaluation runs. It does not
generate loops.

## Launch the Dashboard

The dashboard needs the `dashboard` extra, which the
[installation commands](getting-started.md#installation) include.

To choose from the runs in your [data directory](getting-started.md#data-directory):

```powershell
uv run --locked --all-extras python -m conductor_eval.analysis
```

To open one run, pass its folder path, or only its folder name if it is in the
data directory:

```powershell
uv run --locked --all-extras python -m conductor_eval.analysis "<run-folder>"
```

pip users can run the same module with `.\.venv\Scripts\python.exe`
instead of the `uv run ... python` prefix.

Then open [http://127.0.0.1:8050/](http://127.0.0.1:8050/) in your browser. Press
Ctrl+C in the terminal to stop.

The dashboard only opens runs saved with `"schema_version": 1`. Older runs stop
with an `unsupported or missing schema_version` error.

## Filters

The bar above the tabs filters every chart by model, root note, scale type,
variation (`standard`, `w_reasoning`, or an effort level) and case. Clearing a
filter shows everything for it.

In runs with `test_reasoning=True`, each reasoning setting appears as its own
model, such as `gpt-5.4 (high)`.

## Tabs

Pass rates count only [eligible loops](evaluation.md#overall-pass).

The screenshots show mock data. The model names and scores are invented.

### Overview
- Total generations, pass rate, best and worst model, total reported cost, and
  average latency of successful requests
- Overall pass rate by model

![Overview tab with summary cards above a bar chart of pass rate by model](assets/dashboard/overview.png)

### Model Performance
- Duration adherence per model, for quarter- and eighth-note cases only
- Major vs minor pass rate per model
- Monophony and polyphony pass rates per model
- Model x root heatmap

![Model Performance tab with duration, scale and texture bar charts and a model by root heatmap](assets/dashboard/model-performance.png)

### Root & Scale
- Pass rate by root note
- Major vs minor pass rate per root note
- Model x root and scale heatmap

![Root and Scale tab with pass rate by root note and a model by root and scale heatmap](assets/dashboard/root-scale.png)

### Chord Analysis

This tab appears when a case includes a chord check. Polyphony alone
doesn't qualify.

![Top of the Chord Analysis tab with a table of chord scores per model and the progression grid in Sequence view](assets/dashboard/chord-analysis.png)

- **Strict loops** shows how many [eligible loops](evaluation.md#overall-pass)
  passed every selected check, including scale.
- **Correct chords** counts each eligible progression position equally.
  A loop can get 3/4 chords right and still fail overall.
- **Missing tones** and **Extra tones** show totals and affected positions.
  For example, **6 in 3/8** means six tones across three of eight positions.

In **Sequence**, hover over a single observation for expected and actual
notes. Switch to **Position** to compare, for example, the first chord
across cases, or **Roman numeral** to group by scale degree and chord quality.

**Case comparison** appears when the run has two or more chord cases. It shows
strict loop scores or chord accuracy by case.
Blank cells and **N/A** mean no eligible results. Expand **Check results
and overlapping failures** to see which checks failed. Each loop counts
once per failure category and can appear in several.

### Latency
- Latency distribution per model
- Latency vs pass rate

![Latency tab with box plots per model and a latency against pass rate scatter plot](assets/dashboard/latency.png)

### Cost
- Total cost by model
- Cost per generation vs pass rate

![Cost tab with total cost by model and a cost against pass rate scatter plot](assets/dashboard/cost.png)

### Reasoning

This tab appears when the run used `test_reasoning=True`.

- Effort impact: pass rate at the highest effort minus the lowest, per model
- Reasoning toggle: pass rate, latency and cost with thinking on and off, for
  models without effort levels
- Cost-effectiveness: cost vs pass rate, with a line joining each model's
  effort levels

![Reasoning tab with effort impact, the reasoning toggle comparison and cost-effectiveness](assets/dashboard/reasoning.png)

### Error Patterns
- Generation failure rate per model
- Most common incorrect pitch classes per model
- Incorrect intervals from the prompted root per model, such as m3 or P5, which
  helps spot systematic confusions
- Actual vs requested duration of incorrect notes per model

The pitch and interval charts count loops, not notes. A loop that plays the same
wrong pitch class ten times counts once.

![Error Patterns tab with failure rate, incorrect pitch, interval and duration charts](assets/dashboard/error-patterns.png)

## Exporting

Click **Export Full Run** to save each chart as an HTML file, plus a combined
`dashboard.html`, in an `analysis/` folder inside the run. Exporting again
overwrites those files.

The export always covers the **full run**. Filters affect only the live view.

The combined report and the chord charts with a view switcher include Plotly and
work offline. Other individual charts load Plotly from a CDN and need
internet access. None require a running Dash server.
