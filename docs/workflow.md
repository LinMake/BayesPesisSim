# Running and publishing studies

Open Git Bash in BayesPesisSim. The Windows shortcuts use the existing bayespesis
Conda interpreter without PowerShell or shell activation. In CMD use `run.cmd`
and `publish.cmd`. With Python 3.9–3.11 on PATH, `python run.py` and
`python publish.py` take the same arguments.

## Normal cycle

Start from an updated main after the preceding PR is merged. Check for pending
results before launching costly work. A ready run can go directly to preview.

```bash
git switch main
git pull --ff-only
./run.cmd --check
./run.cmd
./publish.cmd --dry-run
./publish.cmd
```

The check uses synthetic data or checks the existing environment. Running executes
the selected private adapter, validates exactly one new completed run, and saves
a local receipt under ignored `outputs/ready`. It never pushes. A pending receipt
blocks another run of that study. The preview checks the current files against
the receipt, lists the branch and export paths, and leaves Git unchanged.
Only the final command contacts origin and pushes. The assistant handles the
pull request, review and issue #30. Share the printed link or run ID.

Publication uses a temporary checkout. It writes the approved aggregate tables
and receipt under `results/<run_id>/`, appends one EXPERIMENTS.csv row and
refreshes only the latest-run block of PROJECT_STATUS.md. It verifies the
committed diff before pushing to `results/<run_id>`. Your working branch
stays put. The status and ledger changes appear there after merging and syncing.
The first publication from the setup branch also includes the local workflow
commit identified by refs/workflow/bootstrap. Preview lists its files separately.

## Choose or recover a run

- The default comes from experiments/current.txt. Use `./run.cmd --experiment partial`
  for the half-credit pilot or `./run.cmd --experiment role` for the much longer
  four-stream RoleAware and CountOnly match study, including bankroll.
- For a completed local experiment, use `./run.cmd --collect RUN_ID`. This checks
  the saved outputs without running a model. Example for the first handoff
  is `./run.cmd --collect Partial_20261230T161111295336Z`.
- If several runs are ready, add `--run-id RUN_ID` to both publishing commands.
  Review the CSVs before pushing. If a push fails, resolve connectivity or
  authentication and repeat the same command. An identical local results
  commit can be reused. A changed receipt, dirty checkout, different base,
  unexpected remote or existing registered ID stops publication.
- Do not use a force push. If main advanced, synchronize it first and review
  any existing results branch with the assistant before retrying.

## Private prerequisites

This is a launcher for the two current local studies. A Git clone alone does
not include their source adapters, frozen inputs or data. The default private
lab is the sibling `Pesapallo/issue30/outputs`. Override with PESIS_LAB for the
partial pilot. Set PESIS_PYTHON to the full interpreter path if needed.
Keep the existing directory structure for the role launcher.

| Study | Local entry point | Public tables |
|---|---|---|
| partial | Lab partial_pool/compare.py, pooling.py and player_context inputs | comparison.csv |
| role | Checkout outputs/role.py, lab review28 pinned engine and snapshots | role_summary.csv, role_sensitivity.csv |

The partial pilot checks the seven prior input hashes and all 24 comparison
cells. Negative log-loss differences favor partial pooling. The role study
checks the pinned engine manifest, four summary rows and 105 strategy cells.
Receipt hashes identify the original local files before Git line-ending
normalization. Do not copy raw snapshots, per-match bets, private reports
or local paths into the repository.

To add a study, implement its adapter and strict schema checks in
experiments/workflow.py, add a registry summary in publish.py and test with
temporary data before changing experiments/current.txt. Existing historical
ledger entries summarize selected decisions. Blank bankroll columns mean
the experiment was evaluated at opportunity level only.

Run workflow tests with `python -m unittest discover -s tests -p test_workflow.py`.
The Git integration test restricts transport to temporary local files.
