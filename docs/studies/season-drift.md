# Season drift in frozen #47 forecasts

Offline descriptive study. Keep the two input tables local. The public
analyze function returns aggregate frames only. No fitting or tuning.

## Python 3.10 example

From the repository root in Git Bash with project dependencies installed

```bash
export PYTHONPATH=src:tests
python -m unittest test_season_drift
python - <<'PY'
from test_season_drift import example
from pesisresearch.season_drift import analyze
forecasts, prices = example()
scores, mix, ledger = analyze(forecasts, prices)
print(scores.query("stream == 'pooled' and subset == 'priced' and year == 'change' and band == 'all'")[["series","logloss","brier"]])
print(mix.shape, ledger.shape)
PY
```

The example is synthetic. For local use substitute two in-memory frames.

- Forecasts have one row per game_id, stream (0–3) and model (TrackRun2,
  CleanClock, CleanClock47, FourthOpen, FourthOpen47). probability is home
  win probability in [0,1]. result is 1 for a home win and 0 otherwise.
  year is the match year (2023–26). day and cutoff_day are calendar dates
  at midnight, with cutoff_day no later than day. All metadata must agree
  across the 20 rows per fixture. Use a single consistent ID type.
- Prices have one row per priced game_id with finite two-way decimal
  odds_home and odds_away above one, restricted to 2025–26. Check the
  frozen source hashes and expected 900 matches and 442 prices upstream.
  A fixture absent from every input cannot be detected by matching alone.

## Reading the reports

The pooled stream averages probabilities before any scoring or settlement.
Individual streams are sensitivity checks. Subsets overlap. strict requires
cutoff before match day. priced_strict intersects strict and priced.
unpriced includes earlier years. Equal dates cannot prove pre-match timing.

Scores report annual and fixture-weighted combined means. Change means
2026 minus 2025 and requires both years. For change rows n counts both
years and days is the smaller day count. Negative loss differences favor
the first series in a contrast. Log loss uses a 1e-15 probability floor.
Calibration in the large is prediction minus observed home frequency
(bias). In contrasts these columns are themselves paired differences.
The market uses normalized reciprocal prices. Each priced model loss is
market loss plus its model-minus-market contrast. Home market probability
below .35 is low, above .65 high and the closed interval middle.

Percentile 95% score intervals use 2,000 whole-day bootstrap draws within
year and reporting cell (seed 270037). Every comparison retains model
pairs. Fewer than five days flags sparse estimates. One day gives a point
interval. Absent cells are omitted. No interval is computed for the mix
breakdown or ledger. Do not combine marginal bounds as independent errors.

Mix uses only bands present in both years, with each year's remaining
weights renormalized. For each loss, sum the change in band weights times
the average band loss (mix) and the change in band losses times average
weights (within). Their sum equals change on common support. Excluded
fractions refer to the original annual sample. A missing year has undefined
excluded mass. No shared band yields undefined changes.

Ledger uses the existing settle and describe with 1,000 initial wealth,
quarter Kelly, .10 minimum expected edge, .05 cap and simultaneous daily
settlement. Compare annual resets separately from continuous compounding.
ROI divides profit by turnover. Drawdown uses the running peak including
initial wealth. For each #47 arm versus its parent, selection includes
added, removed and switched sides. stake_effect is the profit difference
on retained identical sides including changes in opening wealth. Together
they give profit_delta. Removing up to five largest positive profits keeps
all other stakes fixed without replaying wealth.

These reused seasons and selected prices support descriptive comparisons
only. A shift in a component cannot establish why performance changed.
