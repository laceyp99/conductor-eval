# Conductor Eval

Conductor Eval measures how well AI models generate MIDI loops against musical
constraints. It runs evaluations through the public `conductor-core` engine,
applies deterministic MIDI checks, saves results, and provides an optional
Plotly Dash dashboard for analysis.

## Guides

- [Getting started](getting-started.md): install Eval, run a first evaluation,
  and choose where data is stored.
- [Evaluation guide](evaluation.md): configure cases, models, reasoning
  settings and checks, and read the saved results.
- [Analysis](analysis.md): explore a saved run in the dashboard and export it.
- [Development](development.md): validate changes, preview the docs, and find
  your way around the code.

## Project boundaries

Core owns generation and provider routing. Eval owns evaluation, deterministic
checks, and reporting. The dashboard reads saved runs and does not generate
loops.
