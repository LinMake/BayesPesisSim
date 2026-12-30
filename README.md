# BayesPesisSim

Bayesian match reconstruction and simulation for Miesten Superpesis. The first release covers summer matches in 2021–2026. It includes a historical match reader, event audit, rolling model fits, three forecasting approaches and an optional betting backtest. The simulator has no dependency on the Siamese network.

## Experiment workflow

[Project status](PROJECT_STATUS.md) · [Experiment ledger](EXPERIMENTS.csv) · [Run and publish](docs/workflow.md)

From Git Bash use `./run.cmd`, review the summary with `./publish.cmd --dry-run`, then use `./publish.cmd` to push a results branch. Existing completed runs can be collected without recomputing. These studies require the private research workspace.

## Start here

Use Python 3.10 in a fresh virtual environment. From the checkout root in PowerShell, run

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -e .
.venv/Scripts/python -m unittest discover -s tests -v
```

Select the same interpreter in Visual Studio Code. The scripts use # %% cells. Use the terminal for multiprocessing on Windows. The unit tests run without private data. Two additional regression tests run when the local predictions file exists.

## Reproduce the study

Read the [data contract](data/README.md) and create your ignored config/local.yaml. Use the environment above to run the following scripts in order.

| Script | Purpose |
| --- | --- |
| 01_prepare_data.py | Convert local source archives to compact event groups |
| 02_reconstruct_matches.py | Replay games and independently read back the exported transitions |
| 02b_audit.py | Reconcile individual credits with the 2021–2026 player archive |
| 03_train_model.py | Build appearances, estimate run values and fit weekly player and team effects |
| 04_simulate_matches.py | Produce rolling 2023–2026 forecasts |
| 05_validate_model.py | Compare seasonal probability quality |
| 05b_prepare_odds.py | Optional. Install with `conda install openpyxl`. Reads matches_2025.xlsx and superpesis_2026_odds_finished.xlsx from Downloads and creates local data/odds.csv |
| 06_backtest_bankroll.py | Optional, requires odds. The default 2,000 uncertainty refits can take hours |
| 07_predict_match.py | Replay a known fixture forecast using its archived starting lineup |

For example, run `.venv/Scripts/python scripts/07_predict_match.py 128925` after training. The single-game script accepts a historical game ID. A prospective fixture interface remains open work.

## Research guide

For [issue #30](https://github.com/LinMake/BayesPesisSim/issues/30), see the
[lone-third tactical audit](docs/studies/tactical-holds.md) for the combined revision checks,
evidence rules and private replay command.

For the integrated runner studies, see the [historical validation](docs/studies/runner-validation.md)
and [reproduction instructions](docs/runner-runbook.md).

After step 05, run `scripts/08_audit_history.py` and `scripts/09_validate_research.py` with the same interpreter. They write new snapshots under outputs/research. Step 09 can reuse the optional local prices and completed step 06 checkpoints.

- [Research plan and experiment sequence](docs/research-plan.md)
- [Conditional scoring versus TrackRun2, issue #30](docs/studies/finish-study.md)
- [Player scoring, censored outcomes and bankroll comparisons](docs/studies/player-scoring.md)
- [Audit and validation runbook](docs/research-runbook.md)
- [Historical archive findings](docs/studies/archive.md)
- [Frozen baseline results](docs/studies/H00.md)
- [Controlled history experiments](docs/studies/H-design.md)
- [Results for 35 historical variants and two selection checks](docs/studies/H-screen.md)
- [Fresh-seed replication](docs/studies/H-replication.md)
- [Advancement opportunities and experiment design](docs/studies/advancement-design.md)
- [Elementary advancement results](docs/studies/E.md)

- [Model and code walkthrough](docs/model.md)
- [Data integrity audit](docs/data-integrity.md)
- [Historical rules and limitations](docs/roadmap.md)
- [Experiments and historical findings](docs/experiments.md)
- [Results and reproduction notes](results/README.md)

The historical batting-role forecast achieved 0.53663 log loss across 448 games in 2025–2026. The uncertainty around betting returns was large. The historical analysis does not establish a reliable profit.

## Contributing

Keep match reconstruction independent of the final score. Fit priors using earlier matches, add a test for each new rule and report changes by season. Preserve the frozen baseline when changing the treatment of event order or player identities. Never commit private archives, odds or generated predictions.
