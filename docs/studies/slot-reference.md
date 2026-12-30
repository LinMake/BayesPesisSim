# Independent slot residual check for #30

TrackRun2 stays frozen. This standalone sensitivity check leaves the private study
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

For each 2023–26 year use only earlier errors from 2022 onward. Within player
and mask, pool joker slots 10–12. For each role compute sum(y−p) divided by
(sum(p(1−p)) + 7.5) using Execution p. This independent interpretation of strength
30 uses one penalized logistic Fisher step with 30 neutral trials at p=.5.
Subtract the prior exposure-weighted mean of those shifts across roles before
adding to the Execution logit. New roles and single-role histories retain the
original probability exactly. The blind comparator applies the same step across
all roles without centering. Verify the estimator against the private specification
before comparing results. Different penalties define different experiments.

From Git Bash with the project environment active, choose unused private paths.

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p test_slot_reference.py
PYTHONPATH=src python -m pesisresearch.slot_reference "$HOME/confirmed.csv" > "$HOME/slot_check.csv"
~~~

Verify 93,636 evaluation rows across 898 games, full annual coverage and matching
control metrics. Support denotes earlier confirmed errors available since 2022.
Delta is residual minus comparator log loss. The normal 95% interval clusters
paired losses by game (undefined for one game). Calibration is mean prediction
minus observed frequency. Deterministic, no seeds. Inspect worst year, new roles,
Brier and calibration. New roles must tie Execution. Treat uncertain or seasonally
unstable gains as inconclusive. Require improvement over Execution and blind
before considering further research. Seasons are exploratory. Historical validation
pending. No match or bankroll inference.
