# [01/09] Model scoring attempts separately from holds

**GitHub-only implementation assignment.** Commit directly to `agent/01-scoring-gate`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/scoring_gate.py`
- `tests/test_scoring_gate.py`
- `docs/work-orders/01-scoring-gate.md`

## Objective and boundary

Implement the eligibility audit and a pre-turn probability of **attempt given a classified attempt or hold**. This differs from the recorded-tag rate in scoring_attempt.estimates. Read runner_outcomes.link, joint_advance.screen, opportunity.labels and scoring_attempt.pooled. Expose pure functions for DataFrames. Do not rewrite replay parsing.

## Required API

- classify(linked) -> (classified, audit). Accept runner_outcomes.link-shaped rows with D, year, outs, s, slot, mask, isolated, linked, usable, quarantined, unaligned, evidence, batter, state_batter, attempt and resolution. Validate linked state and actor agreement. Keep all keys in an audit with exactly one reason per row. Reject or quarantine missing required values, unsupported origins, non-regulation, mixed runners, conflicting batters, contradictory or unaligned evidence and unsafe rows. Reuse existing flag semantics where applicable. Do not pass holds through the success-only joint_advance.adapt filter.
- confirmed + score => attempt_y=1, success_y=1. confirmed + wound or out => 1,0. non-attempt + hold => 0,NA. Other combinations, including unknown pickoffs, missing evidence and unresolved movements, stay outside both fits. A wound is a failed attempt without necessarily being an out. A batter's kunnari alone never credits the starting runner. Do not infer success from total runs.
- fit(history, cutoff_year) -> model on classified D, year, outs, slot and attempt_y. Global Jeffreys mean (hits+0.5)/(n+1), then pool by outs with 20 pseudo-observations and by (outs, role) with 40, role=(slot-1)//3. Include support counts. predict(model, query, baseline, enabled=False) -> float64 vector. Unseen cells use their parent. With no training data return baseline.
- redistribute(attempt_p, success_p, other_p) -> (n,4) masses in order other, hold, failure, success. Preserve other_p and split the remainder by the two conditional probabilities. Do not equate category 2 of credit_tables with a verified hold. Local integration will need tagged subgroups for that split.

## Acceptance examples

Use six distinct keys for score, wound, ordinary out, hold, pickoff and unresolved. Expect four training rows, three attempts and one success. Add mismatched batter, valid and contradictory kunnari, and a multi-runner counterexample. With a=.6, q=.25 and other=.2 expect [.2,.32,.36,.12]. Test boundary probabilities, unknown labels, row order and inactive parity. Show a synthetic record-to-prediction-to-mass example.

## Working agreement for the GitHub-only implementer

This draft starts with a specification. Implement on **this PR's head branch** and push commits to it. Do not merge or open a replacement. Branches 01–09 start independently at the same main commit. No sibling imports or assumptions that another PR has landed. Use the specified API, inject synthetic upstream outputs, and include a runnable example in this file. Keep edits within the listed files. If a shared interface must change, explain the proposed change on this PR and pause only the affected part.

Read docs/studies/late-order.md and docs/studies/order-clock.md. Source under src/pesisresearch is authoritative for existing interfaces. No private inputs, config/local.yaml, trained snapshots, odds, network calls or machine-specific paths. Do not invent historical results, change production defaults, or commit generated outputs. Preserve the baseline RNG stream. Avoid import-time work. Use existing requirements, Python 3.10, pathlib, NumPy/pandas/SciPy and unittest. No global pandas or RNG settings. Keep the public functions documented, deterministic and free of input mutation.

### Shared contract for this series

Implement only fields relevant to this task. These are **new adapter contracts**, not claims that one file already contains all fields. A is the ordered appearance key (game_id, period, inning, turn, appearance). D is A plus origin. IDs are positive integers or explicitly missing. year is the match season. Regulation period 0–1, inning 0–3, appearance starts at 1 per half, batting slot 1–12, outs 0–2, s = 8*outs + mask. Begin with a lone runner on third (origin=3, mask=4). left counts eligible batters including the current batter after skips, 1–12. prior counts runs in this half strictly before the appearance. Pre-turn ID fields are batter, runner, pitcher and opp (defending team). Never confuse slot with player ID. Restrict estimates to past seasons, use projected identities and simulated state at inference. Missing identities back off explicitly. No use of eventual outcomes, runs on this turn, ending labels, final lineup changes or prices as predictors.

For supervised fits filter year < cutoff_year before learning any vocabulary, normalization, support or priors. Do not mutate, reorder or expand queries. Never use a DataFrame index as an event key. Reject duplicate training D and inconsistent encodings. Predict on unlabeled queries. Show that appending contradictory future labels to history cannot change earlier estimates. Fit and predict inactive paths must preserve supplied baseline values exactly. Distinguish invalid inputs from valid sparse fallbacks. Report sample and exclusion counts. Include tiny constructed positive, negative, sparse and malformed cases. No dependency on an unavailable integration run.

### Handoff

- [ ] Commit implementation, focused synthetic tests and a usage example. Run the focused tests and python -m unittest discover -s tests with src on PYTHONPATH. Report exact commands, versions and pass/fail/skip counts. If blocked by dependencies, state the precise failure.
- [ ] Post a PR comment with changed files, public signatures, example input/output, edge cases, unresolved assumptions and the exact local integration hook. Keep this PR open for review. No claims of model improvement from synthetic fixtures.
- [ ] Maintainer owns private replay mapping, simulator wiring, byte-for-byte inactive parity, rolling 2023–26 Miesten Superpesis evaluation, independent streams, structural checks, date-paired log loss/Brier plus AUC, ECE and accuracy, and the 2025–26 bankroll grid. Each feature will be switched on separately. No historical run required from this agent.

Focused command with src on PYTHONPATH

```text
python -m unittest discover -s tests -p test_scoring_gate.py
```

## Usage (implemented in `src/pesisresearch/scoring_gate.py`)

Runnable from the repository root with `PYTHONPATH=src python example.py`, where example.py is:

```python
import pandas as pd
from pesisresearch.scoring_gate import classify, counts, fit, predict, redistribute

def row(app, resolution, attempt, year=2024, outs=0, slot=2, **kw):
    r = dict(game_id=1, period=0, inning=0, turn=0, appearance=app, origin=3, year=year,
             outs=outs, s=8 * outs + 4, slot=slot, mask=4, isolated=True, linked=True,
             usable=True, quarantined=False, unaligned=False, evidence="none",
             batter=20 + app, state_batter=20 + app, attempt=attempt, resolution=resolution)
    return {**r, **kw}

linked = pd.DataFrame([
    row(1, "score", "confirmed"), row(2, "wound", "confirmed"), row(3, "out", "confirmed"),
    row(4, "hold", "non-attempt"), row(5, "out", "unknown"),   # pickoff
    row(6, "unresolved", "unknown"), row(7, "score", "confirmed", batter=99),
])
classified, audit = classify(linked)
print(audit.reason.tolist())
print(classified[["appearance", "outs", "slot", "role", "attempt_y", "success_y"]])
model = fit(classified, cutoff_year=2025)
print(model["status"], model["positives"], model["negatives"], round(model["global_p"], 6))
query = pd.DataFrame(dict(outs=[0, 2], slot=[2, 11]))
a = predict(model, query, baseline=0.5, enabled=True)
print(a.round(6), predict(model, query, baseline=0.5))
print(redistribute(a, success_p=0.25, other_p=0.2).round(6))
print(redistribute(0.6, 0.25, 0.2))
# One-class training (no holds before the cutoff) falls back to the baseline.
attempts_only = classified[classified.attempt_y == 1]
one = fit(attempts_only, cutoff_year=2025)
print(one["status"], one["positives"], one["negatives"],
      predict(one, query, baseline=0.5, enabled=True))
print(attempts_only.success_y.tolist())
```

Output:

```text
['attempt', 'attempt', 'attempt', 'hold', 'unknown_attempt', 'unresolved', 'batter_mismatch']
   appearance  outs  slot  role  attempt_y  success_y
0           1     0     2     0          1        1.0
1           2     0     2     0          1        0.0
2           3     0     2     0          1        0.0
3           4     0     2     0          0       <NA>
supported 3 1 0.7
[0.712121 0.7     ] [0.5 0.5]
[[0.2      0.230303 0.427273 0.142424]
 [0.2      0.24     0.42     0.14    ]]
[[0.2  0.32 0.36 0.12]]
no_holds 3 0 [0.5 0.5]
[1.0, 0.0, 0.0]
```

The pickoff (unknown attempt), the unresolved movement and the mismatched batter stay outside both fits. Four training rows give three attempts and one success. The all-outs-0 history leaves outs 2 unseen, so its prediction falls back to the global Jeffreys mean 0.7. `predict` without `enabled=True` returns the baseline unchanged. Audit reasons, in check order, are listed in `scoring_gate.REASONS`; kept rows read `attempt` or `hold`. `counts(audit)` gives sample and exclusion counts by year and reason.

### Support status and fallback (review round 2)

`fit` reports `positives` (training attempts), `negatives` (training holds) and `status`:
`supported` only when the seasons before the cutoff contain both classes, otherwise
`no_training`, `no_holds` or `no_attempts` (`supported` is the matching boolean). For any
unsupported status `predict(..., enabled=True)` returns the supplied baseline exactly, after
still validating the query's outs and slot. This matters for the existing linked replay export,
where almost every hold is an unknown attempt: the attempt-only training seasons would otherwise
give a near-certain attempt forecast. The gate does not widen the hold definition: unknown holds,
pickoffs and unresolved rows keep their own audit reasons (`counts(audit)`), and any alternative
replay definition is the maintainer's. `classify` still returns confirmed `success_y` labels for
every kept attempt, independent of the fit status, so a success model can use them.

Further validation: a supplied `runner` must be a positive whole number (`invalid_id`; a missing
runner stays `actor_conflict`); nullable booleans with `pd.NA` give `missing_value`; and
`cutoff_year` must be an integral season (2025 or 2025.0; 2024.5, NaN, booleans and strings
raise ValueError).

### Explicit context guard (review round 3)

`fit` and `predict` both guard the explicit lone-third context whenever the columns are present:
`origin` = 3, `mask` = 4, `s` = 8 * outs + 4, `period` 0–1 and `inning` 0–3 (a missing value is
out of scope; a non-numeric one raises ValueError). Absent columns are not checked, so a minimal
outs/slot query and a classify()-shaped history (no `mask`) keep working.

- In `fit`, training rows (year < cutoff) outside that scope are excluded before support and
  priors and counted in `out_of_scope` (also inside `excluded`). Labeled rows with, say,
  `origin=1, mask=1, s=1` or `period=2` therefore no longer give a "supported" model; if
  nothing in scope remains the status is `no_training`, or a one-class status.
- In `predict(..., enabled=True)` an out-of-scope query row keeps its own baseline value, so a
  mixed batch moves only the supported rows:

```python
import numpy as np, pandas as pd
from pesisresearch.scoring_gate import fit, predict
x = pd.DataFrame([dict(game_id=1, period=0, inning=0, turn=0, appearance=1, origin=3,
                       year=2024, outs=0, slot=1, mask=4, s=4, attempt_y=1)])
q = pd.concat([x, x.assign(appearance=2, attempt_y=0)], ignore_index=True)
test = pd.concat([x, x.assign(origin=1, mask=1, s=1), x.assign(period=2), x.assign(inning=4)],
                 ignore_index=True)
print(predict(fit(q, 2025), test, np.full(4, .4), True))      # [0.5 0.4 0.4 0.4]
print(fit(q.assign(origin=1, mask=1, s=1), 2025)["status"])   # no_training
```

Unknown attempts, pickoffs and unresolved rows remain excluded by `classify` as before.
