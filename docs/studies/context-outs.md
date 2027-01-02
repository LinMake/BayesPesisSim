# Third outs by remaining batting depth

Offline comparison on the #46 six-class panel. No change to forecasts or
simulation. The primary comparison is context_30 against empty_30. Inspect
joint_30 and depth_30 on the same starts to separate the value of depth
from the additional fourth-reply estimate.

## Reproduce with synthetic data

From the repository root in Git Bash with project dependencies installed

```bash
export PYTHONPATH=src:tests
python -m unittest test_context_outs test_joint_reply test_reply_pooling test_role_kernel_trace test_reply_adjustment
python - <<'PY'
from test_context_outs import co, example
h, q = example()
p = co.predict(h, q)
r, audit = co.evaluate(p, q)
print(r.iloc[0][["starts","eligible","n","live","games","n_fourth","n_depth_only"]])
PY
```

Expect 9 starts, 7 eligible and scored, 3 live scoreless, 6 games, 2 with
fourth-cell support and 5 using depth alone. This is a mechanics check.

## Local input mapping

Follow [the #46 mapping](joint-reply.md) including the observed full-half
trace and adjudicated successor checks. Keep private rows and IDs local.
Filter to regulation periods 0 and 1, s=17, turn=1, innings 0–3. Supply
all history, including initial training years. Pass fourth replies once
per appearance for evaluation, including quarantines. Example for the
validated observed panel

```python
from pesisresearch import context_outs as co

h = observed.loc[observed.period.isin([0, 1]) & observed.s.eq(17)
                 & observed.turn.eq(1) & observed.inning.isin(range(4))]
q = h.loc[h.inning.eq(3) & h.year.between(2023, 2026)]
fields = co.jr.KEY + ["s", "slot", "left", "batting_before", "fielding_before"]
p = co.predict(h, q[fields])
report, audit = co.evaluate(p, q)
```

Use rotation_exposure.trace left (regular positions plus unused jokers,
including the current opportunity) before the play. Do not substitute
capacity, next_left or a count of later appearances. Leave unavailable
depth missing. Known values must be integers 1–12. For optional diagnostics
supply period runs before play oriented to batting and fielding sides.
Margin tiers are down 3+, down 1–2, tied and ahead. Appearance phases
are 1–4, 5–8 and 9+. Neither margin nor phase changes probabilities.

## Estimation

Use joint_reply.classify for earlier training and held-out labels. Keep
the #46 quarantine, overlap flags and priority for confirmed third outs.
Terminal 24 alone provides insufficient evidence. Only years strictly
before each prediction season contribute. Keep Empty 30 and Joint 30
unchanged. Let b be the #46 role baseline third-out probability shared
by Empty 30. Within slot band (1, 2–3, 4–6, 7–9, jokers) and left
(1–3, 4–6, 7+) estimate

- depth = (all reply third outs + k × b) / (all reply starts + k)
- context = (fourth reply third outs + k × depth) / (fourth reply starts + k)

Both counts exclude quarantines. The first includes earlier seasons' fourth
replies. This nested reuse is heuristic. Freeze k=30 at both levels, with
10 and 100 sensitivities. Hold the non-third conditional proportions of
Empty 30 fixed by multiplying each by (1 − new rate) / (1 − b).
No structural zero gains mass. Missing depth, no cell or boundary b keeps
Empty 30. Absent fourth support uses depth. No common history leaves an
unsupported prediction excluded from paired losses.

## Reading reports

Select year and band, depth, phase and tier equal to "all" with min_controls
zero for the pooled row per contrast. Other views overlap. They include
annual scores, individual margins, phases, depth and slot bands, combined
slots 2–6 and exact four-field cells. Separate min_controls 1 and 5 rows
require that many eligible innings 1–3 earlier-season observations matching
all four fields. Unknown depth or margin cannot qualify. These restrictions
are descriptive checks only. No causal interpretation follows.

Starts include quarantines. Eligible counts include unsupported starts.
Compare mean class probability to observed class count divided by scored n.
Support counts can overlap. The n_ fallback counts partition eligible rows.
Brier sums six squared errors or uses one binary third-out error. Natural
log losses use a 1e-15 floor for scoring. Negative differences favor variant
over reference. Percentile 95% intervals resample contributing games within
each season and view, pairing all arms and appearances (2,000 replicates,
seed 270037). Sparse intervals may collapse. Fits remain fixed and repeated
use of historical seasons limits interpretation.
