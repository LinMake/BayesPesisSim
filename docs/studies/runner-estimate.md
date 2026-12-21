# Joint runner assignment estimate

`pesisresearch.movement_model` estimates who occupies each destination base after a regulation appearance. It uses the shared contract: state s = 8 * outs + occupancy mask, item = 25 * runs + t, and per destination base a source code of 0 empty, 1–3 pre-play base, 4 batter or -1 unresolved.

## Estimate

`fit_lookup(rows, year, min_support=5)` returns `{(s, item): (sources, cdf)}` with sources of shape (K, 3) int8 and cdf of shape (K,) float64. It only reads rows with `year < year`. These rows must be valid, complete (no -1) and legal. Each row of `sources` is an observed complete joint assignment. Mass is its empirical count. Rows are ordered by descending count, then lexicographically by source codes. The final CDF entry is set to exactly 1.0. There is no smoothing or pooling, so a move that was never observed in training gets no mass. That includes every impossible move.

The support threshold is the number of complete training rows for the key. A key with fewer than `min_support` (default 5, not tuned) is omitted, and the engine keeps the conservative `conditional.next_owners` fallback. Terminal items (t = 24) can only map to (0, 0, 0).

Legality is checked by a small internal guard, `reason(s, item, sources)`, which is independent of the sibling checker. It rejects these cases:

- codes or states out of range
- terminal rows with an occupied base
- outs that decrease
- source codes that disagree with destination occupancy
- a source from an empty pre-play base
- a backward move
- a duplicate source
- passing (the batter ranks behind base 1, which ranks behind base 2, which ranks behind base 3, and survivors must keep that order)
- more survivors, runs and added outs than participants

Removed runners can be wounded rather than out, so the last check is an inequality. If a valid training row is malformed, `fit_lookup` raises `ValueError`. Rows marked invalid are never inspected. Rows from the forecast year or later are never inspected either, so changing their labels cannot change the fit.

`audit(rows)` labels each row as `complete`, `unresolved`, `invalid` or `malformed:<reason>`. `diagnostics(rows, year, min_support)` reports each key seen in any year. For each key it gives the following counts:

- complete, unresolved and invalid training rows
- distinct assignments
- held-out complete rows in `year`

It also gives a status: `supported`, `sparse` (some training rows but fewer than the threshold) or `unseen` (no training rows).

`score(lookup, frame)` scores each observed assignment:

- `covered`: whether the key is in the lookup. Missing keys are abstentions with NaN scores.
- `p_joint`: the probability of the observed joint assignment.
- `brier_joint`: the Brier score over the whole outcome space. An observed assignment outside the support has `supported=False` and adds 1.
- For each base, the point prediction `pred{b}`, the probability of the observed code `p{b}` and the Brier score of the marginal code distribution `brier{b}`.

The point prediction is the first (most frequent) joint assignment.

## Chronological validation

The CLI fits one fold per forecast year (2023–2026 by default) using only earlier years. Every fold compares three methods on the same held-out transitions. These are the valid, complete and legal rows of the forecast year. The methods are:

- `next_owners`: the existing conservative rule. Each pre-play runner is identified by its base number, the batter by slot 4, and unknown (12) on an occupied destination is an abstention.
- `lookup`: the fitted lookup. A missing key is an abstention.
- `lookup+fallback`: the lookup where the key is present, otherwise `next_owners`. This is how the engine would combine them.

This is an **oracle-input, per-appearance** evaluation. The pre-play identities are taken as known for every appearance. It does not measure identity tracking over a whole half, where uncertainty compounds after the first unidentified play. The existing benchmark of 78.35%, 9.60% and 0.20% on bases 1–3 is the simulator's tracking coverage. It is not comparable to these figures and is left unchanged.

For each base, eligible destinations are occupied destinations. Joint rows are held-out transitions with at least one occupied destination. Terminal and empty-destination rows count in `transitions` but are not eligible. The CLI reports these quantities:

- `identified`: the eligible count minus `abstained`
- `correct` and `wrong`: abstentions are never counted as wrong
- `coverage`: identified / eligible
- `accuracy`: correct / identified
- `correct_rate`: correct / eligible
- `brier` and `brier_n`: averaged over the rows that have a distribution. These are lookup scores where the key is covered, otherwise a point mass on a fully identified deterministic prediction (0 if right, 2 if wrong).

Use the exported runner extraction frame. Columns: integer `year`, `game_id`, `s`, `item`, `src1`, `src2`, `src3` and boolean `valid`. Extra appearance keys are ignored.

```powershell
python -m pesisresearch.movement_model rows.parquet --out output/research/runnerEstimate
python -m pesisresearch.movement_model rows.csv --out DIR --min-support 5 --years 2023 2024 2025 2026
```

Outputs. All rows are sorted deterministically, and a rerun reproduces the files byte for byte.

- `folds.csv`: year, method (`next_owners`, `lookup`, `lookup+fallback`), base (`1`, `2`, `3`, `joint`), transitions, excluded (held-out rows that are invalid, unresolved or malformed), keys (lookup size), eligible, identified, abstained, correct, wrong, coverage, accuracy, correct_rate, brier_n, brier, evaluation (the oracle-input statement).
- `transitions.csv`: s, item, train, train_unresolved, train_invalid, assignments, test, status, year.
- `audit.csv`: year, status, rows.

Any malformed valid row in the file aborts the run. Historical results are pending. This change does not alter batting, joker, pitcher, betting or stopping rules, or the simulator.
