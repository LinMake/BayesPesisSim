# Joint fourth-reply benchmark

Offline diagnostic for two outs with first alone (s=17). Estimate the whole
outcome distribution at the start of a fourth-inning reply appearance.
This does not update a transition kernel or select a production model.

## Reproduce the synthetic checks

From the repository root in the project environment, using Git Bash

```bash
export PYTHONPATH=src:tests
python -m unittest test_joint_reply test_reply_pooling test_role_kernel_trace
python - <<'PY'
from test_joint_reply import jr, example
h, q = example()
p = jr.predict(h, q)
r, audit = jr.evaluate(p, q)
print(audit.outcome.value_counts())
print(r.query("year == 'all' and band == 'all' and variant == 'joint_30'"))
PY
```

Expect 9 starts, 2 quarantined, 7 eligible in 6 games and 3 live scoreless.
These artificial counts only exercise the implementation.

## Private mapping

Keep identifiers, traces, predictions and audit rows local. Reconstruct
full observed halves with rotation_exposure.trace before filtering. Take
one observed source and draw only. Join validated state destinations t
one-to-one by year, game_id, period, inning, turn, appearance. Use globally
unique game IDs, zero-based innings and turns, and one-based appearances.
Retain runs, third_out (independent outs evidence), winning_turn, exhaustion,
quarantined and ending from the trace. Verify live t against the actual next
start within the same half. Mark an excluded or mismatched live successor
with ending="quarantined" and unknown endings with "unresolved". Keep
confirmed winning stops even if a kernel fitting flag excludes them.

With a validated joined frame called observed, use

```python
from pesisresearch import joint_reply as jr

h = observed.loc[observed.s.eq(17) & observed.turn.eq(1)
                 & observed.inning.isin(range(4))].copy()
q = h.loc[h.inning.eq(3) & h.year.between(2023, 2026)].copy()
p = jr.predict(h, q[jr.KEY + ["s", "slot"]])
report, audit = jr.evaluate(p, q)
training_audit = jr.classify(h)
```

Each prediction uses only earlier seasons in h. Supply the entire history
including earlier evaluation seasons. No filtering by phase or observed
continuation before prediction. Pass all starts once, including exclusions.

## Partition and denominators

First quarantine excluded starts, excluded successors, unknown flags,
invalid runs or destinations, and contradictions between terminal status,
the independent flags and the trace ending. Terminal 24 alone proves no
third out. Known endings follow third out, winning turn, exhaustion, then
continue in descending priority. Among eligible starts assign in order

1. Confirmed third out, even with runs.
2. Any scoring without a third out, including a winning stop.
3. Other confirmed non-scoring stop.
4. Live scoreless empty (16).
5. Live scoreless first and second (19).
6. Remaining live scoreless destinations.

The audit retains runs, scoring_third and all independent flags. A win or
exhaustion can censor further play. No hypothetical successor is imputed.
Starts equal eligible plus quarantined. On identical adjudicated keys,
the last three classes sum to #45's eligible s=17 live scoreless denominator.
Compare report.live with #45 eligible for matching year and band at phase
all, counting absent live groups as zero. Check exclusions before comparing
different panels. The joint scores use all supported eligible starts (n).

## Estimates and reporting

Baseline uses all earlier replying innings. Add 120 common reply pseudo-
observations in proportion to the six class frequencies to each role
(1–3, 4–6, 7–9, jokers). This differs from #45's all-half training pool.
For fourth replies in the specific slot band (1, 2–3, 4–6, 7–9, jokers),
add k times this baseline vector to the class counts and divide by the
band count plus k. Freeze k=30 as primary and 10/100 for sensitivity.
The overlapping 2–6 group is for reporting only.

The empty-only control uses the same k to smooth the conditional empty
fraction among live scoreless fourth replies toward the corresponding
baseline fraction. Keep total live scoreless mass fixed and preserve the
relative weights of both nonempty destinations. Third-out, scoring and
stop probabilities stay fixed. With no live data or no baseline nonempty
support keep baseline. Inspect empty_level, level and count columns.
Absent fourth replies use role, absent roles use common, and no earlier
support gives missing probabilities and zero scored rows.

Brier is the sum of squared class errors per appearance. Natural log loss
floors the realized probability at 1e-15 for scoring only. zero_hits counts
realized classes assigned exactly zero. For calibration compare mean class
probability with observed class count divided by n. Negative deltas favor
variant over reference. Compare joint directly with empty at each strength
and both against baseline. Annual and pooled 95% percentile intervals use
2,000 game resamples within season and subgroup (seed 270037), keeping
appearances and variants paired. They condition on fitted probabilities,
can collapse with few games, and do not account for repeated exploration
of the same seasons. No historical performance or causal claim follows.
