# Running and publishing studies

Open Git Bash in BayesPesisSim. The Windows shortcuts use the existing bayespesis
Conda interpreter without PowerShell or shell activation. In CMD use `run.cmd`
and `publish.cmd`. With Python 3.9–3.11 on PATH, `python run.py` and
`python publish.py` take the same arguments.

## Normal cycle

On a prepared study branch skip the first two commands and stay on that branch.
Otherwise start from an updated main after the preceding PR is merged. Check for pending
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
Publication from an assistant-prepared study branch also includes its single local
setup commit identified by refs/workflow/bootstrap. Preview lists its files separately.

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

This launcher supports three studies. The private historical inputs and legacy adapters are outside Git. The default private
lab is the sibling `Pesapallo/issue30/outputs`. Override with PESIS_LAB for the
partial and residual pilots. Set PESIS_PYTHON to the full interpreter path if needed.
Keep the existing directory structure for the role launcher.

| Study | Local entry point | Public tables |
|---|---|---|
| residual | experiments/residual.py and private player_context inputs | comparison.csv |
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

## Centered role residual pilot

Run `./run.cmd` on the prepared branch, or select `--experiment residual`.
The historical study is user-operated. It writes one timestamped directory
under outputs/residual. Run `./publish.cmd --dry-run` and review the table,
then `./publish.cmd` to submit the study code and aggregates together.

Keep the Execution player × starting-mask offset fixed. Fit the 2022 forecast
using 2021 records to initialize the error history. For each 2023–26 season use
only errors from earlier out-of-season forecasts. Regular positions have
separate roles and joker positions share one. For each player and base mask
let r be a slot's mean observed minus predicted execution rate and n its
historical confirmed chances. Use w = n/(n+30). Center r using the weighted
average c across that player's slots with weights n × w. Add 4 × w × (r − c)
on the log-odds scale. This is a conservative single score step using 0.25
as the upper bound on Bernoulli variance. Corrections sum to zero weighted
by historical exposures on the log-odds scale. Unseen slots and histories
with one role keep Execution. Player substitutions and labels are observed
for this event diagnostic, so pregame lineups still need separate testing.

The 32 rows compare with Execution (primary), Blind (pooled error correction
ignoring slots), CountOnly and RoleAware. Negative loss differences favor
Residual. Report how many predictions changed. Check results by year, new
slots, sparse slots and established slots. Use paired game intervals. New
slots should match Execution exactly. Require evidence beyond role-blind
calibration before committing to match and bankroll simulations.

The ignored run directory also holds slot_input_private.csv for the independent
[slot diagnostic](https://github.com/LinMake/BayesPesisSim/pull/36).
Keep that file local. Only comparison.csv and a hash receipt are published
with the tracked experiment documentation. The separate reference currently
uses a different information penalty and centering rule.

## Slot verification (#36)

On the prepared study branch run `./run.cmd`, preview with `./publish.cmd --dry-run`
and publish with `./publish.cmd`. The check needs the original private CSV under
`outputs/residual/Residual_20261230T194314108220Z/` and the reference module
from 83030b242914e8c6f0a3ebe02a62442246740f58 under `PESIS_LAB/verify36-code`
or the project root. Both inputs are fingerprinted.

Compare Residual and Blind by event, then require annual and pooled primary
point estimates to agree with #38 within 1e-12. The Fisher variant is exploratory.
Intervals here use game-clustered normal errors. #38 used a paired game bootstrap.
Support breakdowns stay local because history definitions differ. Only the 40
annual and pooled comparisons and receipt can leave the output directory.
This study produces no match odds or bankroll estimates.
