# Fourth-reply empty-base benchmark

Offline only. Compare reply_30 with the unchanged #43 role baseline for the
probability of empty bases (t=16) given a live, scoreless transition from
s=17. Report s=23 separately, conditioning on a live **one-run** transition.
Neither estimate predicts whether play continues or how many runs score.
No transition distribution, simulator, forecast or default is changed.

## Reproduce with synthetic data

From the repository root in the project environment, in a POSIX shell

```bash
export PYTHONPATH=src:tests
python -m unittest discover -s tests -p test_reply_pooling.py
python -m unittest discover -s tests -p test_role_kernel_trace.py
python - <<'PY'
from test_reply_pooling import rp, example
h, q = example()
for model in rp.MODELS:
    p = rp.predict(h, q, model, margin=True)
    r = rp.evaluate(p, q)
    print(model, p.iloc[0][["baseline", "reply_30", "margin_30"]])
    print(r.query("year == 'all' and band == 'all' and s == 17 and variant == 'reply_30'"))
PY
```

Expect six scored s=17 appearances in five games. First CleanClock row
is about 0.659341, 0.638072 and 0.617489 respectively. These are fixture
checks only. Private historical validation is pending with the local team.

## Map private inputs locally

Use validated states.parquet rows, one per appearance. Keep private rows
and identifiers local. All tables share the numeric key year, game_id,
period, inning, turn, appearance. Use globally unique fixture IDs and
one-based appearance within the half. Resolve quarantine and conflicting
records upstream. Do not pass repeated simulation draws as observations.

* History needs s, slot (1–12), usable (boolean), runs, t and end. Include
  all innings and terminal rows. Supply all training seasons for each fold.
  Only usable rows with year strictly before the prediction year contribute.
  No held-out rows are automatically appended.
* Select distinct validated fourth replies (zero-based inning=3, turn=1)
  at s=17 or 23 before conditioning on observed runs or continuation.
  Supply the key, s and slot for prediction. Optional batting_before and
  fielding_before in both tables are period runs immediately before play.
  Orient by the current batting team, swapping home and away when away bats.
  Leave unknown scores missing. Never reconstruct from final scores.
* Outcomes need the same keys and s plus runs and t, exactly one match per
  prediction. Only evaluate applies the observed live/run condition.
  A stop (t=24) never counts as empty.

For an already validated local panel, with optional scores mapped as above

```python
import pandas as pd
from pesisresearch import reply_pooling as rp

def benchmark(states, years, use_margin=False):
    q = states.loc[states.usable.eq(True) & states.year.isin(years)
                   & states.inning.eq(3) & states.turn.eq(1)
                   & states.s.isin([17, 23])]
    fields = rp.KEY + ["s", "slot"]
    if use_margin:
        fields += ["batting_before", "fielding_before"]
    return pd.concat([
        rp.evaluate(rp.predict(states, q[fields], model, margin=use_margin),
                    q[rp.KEY + ["s", "runs", "t"]])
        for model in rp.MODELS
    ], ignore_index=True)
```

## Interpretation

CleanClock excludes terminal rotation_candidate rows. FourthOpen retains
them. For each origin, #43 adds 120 common joint observations to the role
(1–3, 4–6, 7–9 or jokers) before conditioning. With w = 120 / state_total,
baseline = (role_empty + w × state_empty) / (role_live + w × state_live).
Live counts here include only the specified run band. Missing role support
falls back to the common rate. Missing common live support yields NaN.

Within earlier fourth replies pool by origin and slot band (1, 2–3, 4–6,
7–9, jokers), across all phases. Use (reply_empty + k × baseline) /
(reply_n + k), with k=30 primary and 10 and 100 sensitivity checks.
Optional margin estimates repeat this smoothing toward the reply estimate
within batting-minus-fielding tiers (down 3+, down 1–2, tied, ahead).
Missing or unseen tiers use the reply estimate. Zero reply support uses
baseline. Inspect level for the deepest available estimate and the count
columns for support. Nested estimates reuse observations and are heuristic.

Compare annual and pooled mean paired losses on supported appearances (n)
against eligible counts. Negative deltas favor the challenger. Log loss
clips probabilities at 1e-15 and 1 minus 1e-15. Report slots 2–6 together
and separately, with phase splits 1–4, 5–8 and 9+. Overlapping summaries
must not be added. Intervals use the 2.5th and 97.5th percentiles of 2,000
paired resamples (seed 270037) of contributing games within each season
and subgroup. Each game keeps all its subgroup appearances together across
variants. Intervals condition on fitted predictions and can collapse for
sparse groups. They do not measure simulator impact or training uncertainty.
