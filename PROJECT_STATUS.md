# BayesPesisSim handoff

[Issue #30](https://github.com/LinMake/BayesPesisSim/issues/30) tracks the experiments.
TrackRun2 remains the default. The user runs analyses and publishes results.
[Commands](docs/workflow.md) · [Experiment ledger](EXPERIMENTS.csv) · [Working agreement](AGENTS.md)

## Latest registered run
<!-- run-start -->
[Role-aware shrinkage](results/RoleShrinkComparison_20261230T160303999770Z/) ·
[PR #34](https://github.com/LinMake/BayesPesisSim/pull/34) merged. The rerun matched
the original pooled forecasts. Annual reset profit €47.60 and continuous profit €29.69.
<!-- run-end -->

## Research decision
The half-credit pilot tests partial pooling on confirmed opportunities. It gives
full weight to earlier chances in the same slot and half weight to other slots
for that player and base situation. Regular slots are distinct and jokers share a role.
The completed local pilot improves on exact-slot shrinkage but trails CountOnly.
Hold off on large match simulations. Next investigate whether keeping the general
player effect and shrinking only the slot-specific residual preserves transferable skill.
Use prior-season estimates and evaluate new slots separately.

## Context worth keeping
- 2021–22 warm-up, 2023–26 exploratory evaluation. Match validation covers 900 fixtures.
  Conditional execution uses 93,636 tagged chances in 898 games. Missing tags are ambiguous.
- 442 priced games in 2025–26. €1,000 initial bankroll, quarter Kelly, 10% edge, 5% cap.
  Results are sensitive to the edge threshold.
- [Role study](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-8225146408)
  reduced the 2026 penalty but gave up accuracy in earlier seasons.
  Historical x zones were repeatable without clear incremental execution accuracy.
- Local adapters require the private research workspace. The role study uses a pinned
  PR #28 engine. This repository alone cannot rebuild the private archive.
- Current reproducible pilot is partial. Check for an already collected run with
  `python publish.py --dry-run` before starting another run.
