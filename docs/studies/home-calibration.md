# Rolling calibration of home-win forecasts

Offline predictive benchmark. A residual intercept can reflect many sources
of miscalibration and does not identify a causal venue effect. No simulator,
betting or default changes.

## Reproduce the synthetic example

From the repository root in Git Bash with Python 3.10 and project dependencies

```bash
export PYTHONPATH=src:tests
python -m unittest test_home_calibration
python - <<'PY'
from test_home_calibration import example, hc
s = hc.analyze(example())
print(s.query("model == 'TrackRun2' and stream == 'pooled' and year == 'all' and subset == 'all' and band == 'all'")[['method','sd','n','cold','failures','observed','expected']])
PY
```

Expect six fixtures, four home wins, one cold start and zero optimizer
failures. Unchanged expected wins are 2.9. At SD 0.20 the global and
recent estimates give 2.905836 and 2.887089 respectively. This deliberately
small fixture checks mechanics only.

## Private mapping

Call pesisresearch.home_calibration.analyze(forecasts) on the in-memory
#49 table with one row per game_id, stream (0–3) and model. Use all five
models or exactly TrackRun2, CleanClock and FourthOpen. Only those three
controls are scored. Provide probability in [0,1] for a home win, result
as 1 for a home win and 0 otherwise, year (2023–26), and local calendar
dates day and cutoff_day at midnight without timezone. Require cutoff_day
at or before day and identical metadata across all copies. Check frozen
fixture counts and provenance upstream since omissions across every arm
cannot be detected here. No prices required. Keep inputs private and
share only aggregate output.

## Frozen protocol

Average the four probabilities before fitting the primary pooled series.
Separately repeat the full fitting procedure within each stream for
stability. Each prediction uses only results on days strictly before the
earlier of day and cutoff_day. Seasons accumulate without resetting.
No forecasts from the target day enter its fit. The strict sensitivity
scores fixtures with cutoff_day before day using the same fitted forecasts.
Calendar dates alone cannot certify when upstream information was available.

Fit a logistic intercept b with logit(p) as fixed offset. The score is
sum of weighted residuals minus b / SD². Global weights are one. Recent
weights are 2 raised to minus calendar age at cutoff divided by 365,
without normalization. Gaussian prior SD is 0.20 primary and 0.10 or
0.40 for sensitivity. Clip offsets to probabilities [0.000001, 0.999999].
Use safeguarded Newton steps bounded by ±SD² times total weight, bisecting
when necessary. Require absolute score at most 1e-10 within 60 iterations.
Keep the exact original probability on cold starts, zero shift or solver
failure. Log loss floors realized probability at 1e-15 for every arm.

## Reading the aggregate table

Compare pooled full-sample log loss and Brier first. Negative deltas
favor recalibration against the same model and stream. Annual and strict
rows overlap the primary sample. Band membership always uses the unchanged
four-stream mean for that model. Low is below .35, high above .65 and
middle includes both endpoints. Empty groups are omitted.

Observed and expected are home-win counts, bias is predicted minus observed
rate, correction is mean probability change and intercept is mean log-odds
shift. mean_prior averages prior fixture counts. mean_ess averages
(sum w)² / sum(w²), zero at cold starts and undefined for unchanged.
Failures and cold counts refer to affected predictions.

Intervals are paired 95% percentiles from 4,000 resamples of whole match
days within each season and reporting cell (seed 270037). Recompute
fixture-weighted means across sampled seasons with fits held fixed.
Sparse cells may yield degenerate intervals. Reused seasons, dependent
rolling histories and multiple sensitivities limit generalization.
