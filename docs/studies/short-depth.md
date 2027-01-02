# Exact remaining opportunities and third outs

Offline diagnostic on the frozen [#48 input panel](context-outs.md).
No simulator or forecasting change.

## Synthetic reproduction

From the repository root in Git Bash with Python 3.10 and project dependencies

```bash
export PYTHONPATH=src:tests
python -m unittest test_short_depth test_context_outs test_joint_reply
python - <<'PY'
from test_short_depth import example, sd
h,q = example()
s,c = sd.evaluate(sd.predict(h,q),q)
print(s.query("year == 'all' and scope == 'short' and variant == 'short_30' and reference == 'context_30'")[["n","cells","overlap","sparse_cells","third_brier_delta"]])
PY
```

The synthetic panel has nine starts, two quarantines and seven eligible
appearances. Three short appearances occupy three sparse cells, with two
overlapping historical observations. Binary Brier difference is about
−0.015201 in this deliberately tiny example. It provides no historical
performance evidence.

## Private mapping

Use the validated one-row-per-appearance #48 trace and successor mapping.
Keep identifiers, input tables and predict output private. Use only the
two aggregate evaluate outputs for reporting.

```python
from pesisresearch import short_depth as sd

h = observed.loc[observed.period.isin([0,1]) & observed.turn.eq(1)
                 & observed.inning.isin(range(4)) & observed.s.eq(17)].copy()
q = h.loc[h.inning.eq(3) & h.year.between(2023,2026)]
fields = sd.jr.KEY + ["s","slot","left","batting_before","fielding_before"]
scores, calibration = sd.evaluate(sd.predict(h,q[fields]), q)
```

Supply initial training seasons in h. Use pre-play left including the current
opportunity (1–12), never post-play capacity. Map invalid placeholders on
already excluded starts to missing upstream and retain those starts. Orient
pre-play period scores to batting and fielding teams. Retain the #46
independent flags and ending, runs and destination for classification.
Confirmed third outs take precedence even with scoring or exhaustion.
Terminal 24 alone does not establish a third out.

## Estimator and overlap

Freeze Depth 30 and Context 30. Within each forecast year use only earlier
seasons' eligible replies in innings 1–3, grouped by #48 slot band and exact
left 1, 2 or 3. For n such observations and t third outs, estimate
(t + k × Context 30 third-out probability) / (n + k). Freeze k at 30
with 10 and 100 sensitivities. Scale the five other classes together to
retain their conditional proportions and structural zeros. Outside scope,
unknown depth, unsupported history, boundary probabilities or no exact
cell preserve Context 30 unchanged. No year-specific exceptions.

All exact observations also inform the parent depth and role estimates.
None belongs to the parent's fourth-specific counts. This extra weight on
the same outcomes is heuristic. overlap counts shared training observations
once per represented forecast year × slot band × exact left cell. A prior
observation can recur across forecast years. overlap_fourth is zero by
construction. Sparse means fewer than five training observations including
zero. missing_cells is the zero-support subset. Counts refer to cells with
eligible test starts. Status counts partition eligible appearances.

## Outputs

Scores cover all and short starts annually and pooled. Negative differences
favor variant over reference. Six-class Brier sums squared class errors.
Binary Brier scores the third-out indicator. Log loss uses a 1e-15 floor.
Paired 95% percentile intervals resample games within each season and scope
2,000 times with seed 270037. They hold fits fixed and can collapse with
few games. Repeated historical exploration limits generalization.

Calibration uses remaining, band and batting-margin tier with "all" for
aggregates. Views overlap. starts includes quarantines, eligible excludes
them and live counts eligible scoreless continuations. Scoring and
exhaustion counts and their third-out intersections use eligible starts.
Compare observed and expected counts or rates on the same supported n.
Missing rates indicate no scored appearances.
