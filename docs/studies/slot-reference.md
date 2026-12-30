# Independent slot residual check for #30

TrackRun2 stays frozen. This standalone reference leaves the private study
and workflow selector alone. It asks whether earlier role-specific errors improve
held-out execution relative to Execution and a role-blind correction. No simulations.

Use one private CSV row per confirmed chance. Supply unique event, game_id, year,
player, mask (pre-play 0–7), slot (1–12), success (0/1), trained_through (latest
training season across the supplied forecasts), execution, count_only and role_aware
(probabilities). Use the exact same target and eligible panel for every model.
Include 2022 out-of-season Execution predictions trained on 2021 for initialization.
Other comparators can be blank in 2022. Check upstream manifests for leakage,
unique natural keys and exact coverage before use. The program checks declared
cutoffs but cannot verify the private training inputs.

## Methods

Predict each 2023–26 season using only earlier out-of-season errors from 2022
onward. Group by player and pre-play mask. Slots 1–9 are separate roles and
slots 10–12 share one joker role. Each correction adds to the Execution logit.

* **residual** is the main pilot. For each role compute n, mean error
  r = mean(success − execution), and w = n/(n+30). Across roles compute
  c = sum(n w r)/sum(n w). Use shift 4 w (r − c). Centering precedes shrinkage.
* **fisher** preserves the previous sensitivity estimator. Within role take
  sum(y − p)/(sum(p (1 − p)) + 7.5), with p from Execution. Subtract the
  exposure-weighted mean of those steps across roles after shrinkage.
* **blind** uses 4 sum(y − p)/(sum(n)+30) across roles without centering.

The two role adjustments have zero exposure-weighted shift in log odds.
Both preserve Execution exactly for unseen roles and single-role histories.
Blind can adjust new roles with existing player and mask history. All three
preserve Execution without prior player and mask history.

## Running with Git Bash

Use this draft branch and the project Python environment. Run the tests first.
After the user-operated pilot supplies slot_input_private.csv, set SLOT_INPUT
to that file's path. Choose a new private output path outside the repository.

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p test_slot_reference.py
read -r -p "Path to slot_input_private.csv in Git Bash format? " SLOT_INPUT
( set -C
  PYTHONPATH=src python -m pesisresearch.slot_reference "$SLOT_INPUT" > "$HOME/slot_check.csv"
)
~~~

Check the exit status before using the CSV. Shell redirection can leave an empty
file after validation failure. The CLI requires 93,636 evaluation rows across 898
games with 22,717 / 23,934 / 23,617 / 23,368 rows in 2023–26 respectively.
The 2022 history is excluded from those counts. Only synthetic tests should
use predict(rows, full_panel=False). Keep input and row-level predictions private.

## Interpreting the aggregate report

Filter support to all for the pooled and annual comparisons. Each year and the
pooled group contain six model rows per method. Scores describe the model column.
Delta is method minus model mean log loss, so negative favors the method. Self
comparisons give zero. Calibration is mean prediction minus observed frequency.
Compare matching rows with the local study by label and denominator. This
independent diagnostic is separate from the local publisher's receipt format.

The remaining support groups partition each fold into new_base (no player and
mask history), new_role (history only in other roles) and seen. Game counts
can overlap across groups. Check new_role against Execution for exact parity.

For paired 95% normal intervals, center opportunity loss differences by their
overall mean within the reported cell. Sum within game and multiply the sample
standard deviation of game sums by sqrt(games)/n for the standard error.
Intervals are blank for one game. A game bootstrap can produce asymmetric
limits and vary with the seed and resample count. This deterministic normal
approximation can differ especially in sparse groups. Resolve disagreements in
point estimates or coverage before interpreting interval differences.

Inspect worst year, Brier and calibration. Require stable gains against
Execution and Blind before considering further research. These seasons are
exploratory. Private historical validation pending. No match or bankroll inference.
