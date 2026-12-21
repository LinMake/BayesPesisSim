# Estimate runner, batter and pitcher contributions jointly

## Implementation request

Build joint_advance.py as an offline event experiment. Use a frame with year, game_id, origin (1–3), outs, slot (1–12), batter, runner, pitcher, opp, outcome. Map only verified advance/score to 1 and runner out/wound to 0. Exclude holds and unresolved with counts. This estimates success among classified resolutions, not attempt probability. Consume the runner-outcomes branch's eventual export via a documented adapter or use synthetic frames directly. Check actual field names before integration.

For each origin fit a context-only logistic baseline, then add batter, runner, pitcher and defense random intercepts one at a time in a shared likelihood. Use Gaussian priors with fixed documented scales and sparse design matrices. Use an identifiable intercept and centered effects. Specify whether using MAP or a posterior approximation, check convergence and handle unseen players with neutral effects. No matching on realized test outcomes. Fit strictly before the prediction year and score identical eligible folds for 2023–26. Report log loss, Brier, AUC, accuracy, calibration, counts and unseen rates. Report undefined metrics for one-class samples. Compare to separately estimated marginal effects on the same eligibility set. No match integration or production promotion.

Generate deterministic crossed player/opponent data. Test recovery of direction on strong known effects, shrinkage for rare IDs, row-order invariance, no held-out leakage, zero-history handling and collinear pitcher/defense cases. Document identifiability limits and how to run on the eventual local export.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.



## Implementation notes

Module: `src/pesisresearch/joint_advance.py`. Tests: `tests/test_runner_joint.py`.

* Frame (`COLUMNS`): year, game_id, origin (1-3), outs (0-2), slot (1-12), ctx = 12 * outs +
  slot - 1, batter, runner, pitcher, opp, outcome, plus period, inning, turn, appearance for
  traceability. Outcome is success among classified resolutions, not attempt probability.
* `adapt(records)` maps the runner-outcomes export (`runner_outcomes.link()` rows, checked
  against revision 53b3f4b of research/runner-outcomes) to the frame. Used columns: game_id,
  period, inning, turn, appearance, origin, runner, resolution, quarantined, isolated, linked,
  year, outs (states), slot, state_batter (falls back to the replay `batter`), pitcher, opp and
  usable. advance and score map to 1, out and wound to 0. Rows are excluded in this order
  (`REASONS`) and counted by year, origin and reason: not_linked, not_usable, multi_runner,
  quarantined, flagged, unresolved, hold, batter_mismatch (states and replay batter differ),
  missing_id, invalid_context. `kept` counts the retained rows. Unknown resolutions or duplicate
  keys raise.
* Robustness to export changes (research/runner-outcomes 9666902 and later): extra columns are
  ignored. `marker`, `kunnari`, `evidence`, `labels` and `batters` are known audit columns. A
  runner scoring alongside a verified kunnari (`kunnari` = 1, resolution score) is an accepted
  play and is kept; contradicted kunnari evidence and batter-ID changes reach the adapter as
  quarantined (reasons kunnari_contradicted, batter_changed). Conservatively, `flagged` also
  excludes (a) any row with `batters` > 1, (b) a labelled row with a non-empty `reason` and
  (c) any set value in an unknown column whose name matches `FLAG` (quarantin, ambig, flag,
  conflict, suspect, chang, mismatch, attribut, kunnari, warn): True, nonzero, or a non-empty
  string other than false/0/none. On an export without such columns `flagged` is zero, so the
  baseline eligibility set is unchanged.
* `funnel(records)` explains the eligible sample by year and origin as a long table: year,
  origin, step, sequential, overlapping, remaining. Steps are total, each `REASONS` check, kept.
  `sequential` is the number removed at that step after all earlier ones (it sums to total);
  `overlapping` is the number failing that check irrespective of order, e.g. a hold that is also
  multi-runner counts under multi_runner sequentially but under both overlapping; `remaining`
  is what is left. Breakdown rows with NaN sequential follow their step: `flagged:<column>`,
  `quarantined:<reason>` and `unresolved:<reason>` (export `reason`), and after kept
  `evidence:unaligned` / `evidence:contradicted` (all rows of appearances with that kunnari
  evidence). `reasons(records)` gives the per-record first failing reason.
* Why second and third are small (expectation, to be confirmed by `funnel.csv`): only isolated
  starts (occupancy exactly one base) are kept. A runner on second or third often starts with
  another runner behind him, so many second/third records should leave at multi_runner, then at
  hold and unresolved.
* `common(frame, other)` restricts an adapted frame to rows also present in `other` (a second
  adapted export, e.g. before/after a #6 change, or a key list), keyed by game_id, period,
  inning, turn, appearance, origin (`ROW`). Training and test rows both come from the
  intersection, so two exports are scored on identical eligible rows. It returns (frame, report);
  the report per year and origin has export, other, common, only_export, only_other and, when
  `other` carries them, outcome_changed and batter_id_changed on common rows. With the export
  AFTER and other BEFORE, only_export rows enter and only_other rows leave.
  `transitions(records, other)` crosstabs each record's reason in both raw exports
  (year, origin, reason_export, reason_other, n; "absent" if missing on one side).
  Only isolated starts are kept, so the eligibility set and 36-cell context match
  `matchups.examples`; occupancy of other bases is not modelled. The module never imports the
  sibling and reads the export only in `main`.
* Model per origin: logit p = intercept + context + batter + runner + pitcher + opp. The
  cumulative models are Context, Batter (+batter), Runner (+runner), Pitcher (+pitcher) and
  Defense (+opp), each refitted in one shared likelihood. Gaussian priors with fixed scales
  (`SCALES`, logit units): intercept 5, context 1, batter 0.25, runner 0.35, pitcher 0.2,
  opp 0.2. Design matrices are `scipy.sparse` one-hot blocks.
* Estimation is MAP, not a posterior approximation: L-BFGS-B with the analytic gradient on the
  mean penalized negative log likelihood. A fit whose final gradient max norm exceeds 1e-5
  raises ValueError (`strict=False` returns it with `converged=False`). `fits` reports
  iterations, gradient, objective and convergence. The effect `sd` is a diagonal Laplace
  curvature that ignores posterior correlation; descriptive only.
* Identifiability: each block is centred on its training row-weighted mean and the shift moves
  to the intercept, which leaves training predictions unchanged. Unseen contexts and players get
  zero, the exposure-weighted average training level. Effects that always co-occur are not
  separable. A pitcher who only pitches for one opponent is split from that defense by the prior
  variances alone (MAP ratio 0.2^2 : 0.2^2), so only pitcher + opp is identified; the same holds
  for runner/batter pairs that never vary. Effects are associations that include tactics and
  selection into attempts, not causal speed or arm strength.
* `evaluate(frame, years=2023..2026)` fits each origin strictly on years before the fold and
  scores every model on the same test rows. `Marginal` uses `matchups.fit` unchanged
  (separately estimated batter, runner and pitcher effects on its smoothed outs x slot
  background) on the same training rows, summed on the logit scale. Folds without history are
  listed in `skipped`. Metrics come from `metrics.binary`: log loss, Brier, AUC, ECE, accuracy,
  calibration intercept and slope, mean predicted and observed. One-class samples report NaN AUC
  and calibration; empty samples report NaN.

### Private-data command (owner only)

After running the runner-outcomes export:

```powershell
$env:PYTHONPATH = "src"; python -m pesisresearch.joint_advance --export <OUTPUT>/research/RunnerOutcomes_<stamp>/outcomes.parquet --first 2023 --last 2026
```

This writes a new `JointAdvance_<stamp>` research snapshot (or plain CSVs with `--out DIR`;
`--no-marginal` skips the comparison).

Common eligible rows, e.g. after a runner-outcomes change: run each export against the other,

```powershell
$env:PYTHONPATH = "src"; python -m pesisresearch.joint_advance --export <AFTER>/outcomes.parquet --common-with <BEFORE>/outcomes.parquet --first 2023 --last 2026
$env:PYTHONPATH = "src"; python -m pesisresearch.joint_advance --export <BEFORE>/outcomes.parquet --common-with <AFTER>/outcomes.parquet --first 2023 --last 2026
```

`--common-with` also accepts a parquet or CSV key list with the six `ROW` columns. Both runs
fit and score on the same rows; their metrics differ only through labels and IDs.

Outputs:

* `metrics.csv`: year (fold or "all"), origin, model, n, positives, log_loss, brier, auc, ece,
  accuracy, predicted, observed, intercept, slope.
* `calibration.csv`: bin, n, observed, predicted, year, origin, model.
* `fits.csv`: year, origin, model, n, iterations, gradient, converged, objective, intercept,
  `<field>_levels`, `<field>_spread`.
* `coverage.csv`: year, origin, train, test, unseen_ctx, unseen_batter, unseen_runner,
  unseen_pitcher, unseen_opp (fractions of test rows).
* `effects.csv`: field, id, effect, sd, n, year, origin (full model, each fold).
* `skipped.csv`: year, origin, n, reason. `exclusions.csv`: year, origin, reason, n.
* `funnel.csv`: year, origin, step, sequential, overlapping, remaining (of `--export`).
* With `--common-with`: `common.csv` (year, origin, export, other, common, only_export,
  only_other[, outcome_changed, batter_id_changed]); with a second export also
  `transitions.csv` (year, origin, reason_export, reason_other, n). All metrics then refer to
  the common rows only.
* `report.md` and `manifest.json`.

## Provisional historical baseline

Recorded from the owner's run on the private archive (PR #7 comment, run on PR head 23955f3,
before the funnel, flags and common-row support). Provisional; nothing was retuned against it
(priors, models, folds and eligibility are unchanged; on exports without new flag columns the
eligible set is identical).

* The adapter accepted 46,811 rows across 2021–26.
* Held-out 2023–26 counts by starting base were 28,207 / 2,028 / 1,218.
* Pooled full joint vs marginal log loss was 0.662804 vs 0.665844 on first, 0.625269 vs
  0.628275 on second, and 0.664944 vs 0.673557 on third.

These are event outcomes only. No match improvement or significance is established. The smaller
second and third samples are expected to come mainly from the isolation requirement;
`funnel.csv` gives the counts (not yet run on the archive). After the runner-outcomes changes (kunnari attribution, batter-ID changes) compare
the two exports with `--common-with` before reading any difference as a model effect.
