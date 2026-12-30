# BayesPesisSim handoff

[Issue #30](https://github.com/LinMake/BayesPesisSim/issues/30) tracks the experiments.
TrackRun2 remains the default. The user runs analyses and publishes results.
[Commands](docs/workflow.md) · [Experiment ledger](EXPERIMENTS.csv) · [Working agreement](AGENTS.md)

## Latest registered run
<!-- run-start -->
[SlotCheck_20261230T200546335234Z](results/SlotCheck_20261230T200546335234Z/) · Opportunity log loss 0.660264, change vs Execution +0.000883. No match or bankroll evaluation. Review with issue #30 before promotion.
<!-- run-end -->

## Research decision
The centered correction in #38 increased log loss versus Execution in every evaluation
season (+0.000883 pooled). Keep Execution as the opportunity benchmark. Verify #36
against the archived predictions before returning to fourth-inning rotation and
reply continuations in #27 and #37. Reserve bankroll evaluation for match forecasts.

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
- Current study checks #36. Run `./run.cmd` from the prepared study branch. Check for an already collected run with
  `python publish.py --dry-run` before starting another run.
