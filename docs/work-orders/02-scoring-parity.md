# [02/09] Isolate odd versus even run effects on scoring decisions

**GitHub-only implementation assignment.** Commit directly to `agent/02-scoring-parity`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/scoring_parity.py`
- `tests/test_scoring_parity.py`
- `docs/work-orders/02-scoring-parity.md`

## Objective and boundary

Estimate the incremental effect of a possible two-run extension on attempt timing. Hold conditional success and player strengths fixed. Read order_clock.replay, conditional.after_pair, late_order.history and turns.adjust. Use injected attempt forecasts from the normalized contract. No imports from task 01.

## Required API

- prior_runs(appearances) -> integer vector in original order. Require unique A and nonnegative integer runs on one row per appearance. Sort on A, reset on each half, verify contiguous appearance numbers from 1, compute cumulative runs excluding current. Compute before filtering for third-base situations. Do not join multiple origins into duplicate turns. At prediction use supplied simulated prior only.
- fit(history, cutoff_year) -> offsets and support. Require D, year, prior, left, attempt_y and baseline_p. Training probabilities are supplied chronological parent estimates, never fitted by this module. For each of left=1,2,3,4+ fit a single log-odds contrast beta by penalized Bernoulli likelihood with offset logit(baseline_p), x=+0.5 odd, -0.5 even, beta ~ Normal(0,0.5²). Require both parities or use beta=0. Track support by parity, convergence and curvature. Use stable logaddexp/expit. Avoid a free intercept that would recalibrate the baseline.
- predict(model, query, baseline, enabled=False) -> float64 vector using baseline and x*beta. Preserve exact 0/1 endpoints. Training requires finite strictly interior offsets. No change to pair resets or slot consumption. Fit uses actual binary decisions only, excluding unresolved rows upstream.

## Acceptance examples

A half with runs [0,1,0,2,1] gives prior [0,0,1,1,3]. Next half starts at zero. A four-run play has even parity afterward. Shuffling full rows preserves reconstructed values by A. Mutating a current outcome cannot affect its own prior. With identical baseline .4, ten odd successes and ten even failures, odd > .4 > even. Mirrored data reverse the sign. Balanced labels yield zero. Test one-parity fallback, missing turns, repeated D and no change outside a supported band. Provide training and unlabeled inference examples.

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
python -m unittest discover -s tests -p test_scoring_parity.py
```

## Usage

Implemented in `src/pesisresearch/scoring_parity.py`. Public API:

- `prior_runs(appearances) -> np.ndarray[int64]` (columns `game_id, period, inning, turn, appearance, runs`; one row per appearance)
- `fit(history, cutoff_year) -> ParityModel` (frozen dataclass: `cutoff_year`, read-only `beta` of shape 4 for left 1/2/3/4+, `support` DataFrame, `counts` dict)
- `predict(model, query, baseline, enabled=False) -> np.ndarray[float64]` (query columns `prior, left`; optional context `origin, mask, outs, s, period, inning`)

Runnable synthetic example (run from the repository root with `src` on `PYTHONPATH`):

```python
import numpy as np
import pandas as pd
from pesisresearch.scoring_parity import prior_runs, fit, predict

# 1. Reconstruct prior runs on one row per appearance, before third-base filtering.
appearances = pd.DataFrame(dict(
    game_id=1, period=0, inning=[0]*5 + [1]*3, turn=0,
    appearance=[1, 2, 3, 4, 5, 1, 2, 3], runs=[0, 1, 0, 2, 1, 4, 0, 0]))
print(prior_runs(appearances))                        # [0 0 1 1 3 0 4 4]

# 2. Training: lone runner on third, supplied chronological parent forecasts.
history = pd.DataFrame(dict(
    game_id=1, period=0, inning=0, turn=0, appearance=np.arange(1, 21), origin=3,
    year=2024, prior=[1]*10 + [2]*10, left=1,
    attempt_y=[1]*10 + [0]*10, baseline_p=.4))
model = fit(history, cutoff_year=2025)
print(np.round(model.beta, 4))                        # [0.9653 0. 0. 0.]
print(model.support[["band", "n_odd", "n_even", "beta", "status", "converged", "sd"]])
print(model.counts)
# {'rows': 20, 'trained': 20, 'excluded_future': 0, 'excluded_origin': 0, 'excluded_state': 0,
#  'excluded_period': 0, 'excluded_inning': 0, 'fitted_bands': 1}

# Out-of-population rows (other origins, mask != 4, period >= 2, inning >= 4) are excluded
# and counted; a band with only attempts (or only non-attempts) stays neutral.
extra = history.assign(game_id=2, origin=1, mask=1, attempt_y=1 - history.attempt_y)
mixed = fit(pd.concat([history, extra], ignore_index=True), cutoff_year=2025)
print(np.array_equal(mixed.beta, model.beta), mixed.counts["excluded_origin"])  # True 20
one = fit(history.assign(attempt_y=1), cutoff_year=2025)
print(one.beta[0], one.support.status[0])             # 0.0 one_outcome

# 3. Unlabeled inference on simulated prior runs with injected attempt forecasts.
query = pd.DataFrame(dict(prior=[1, 2, 3, 1], left=[1, 1, 5, 1]))
baseline = np.array([.4, .4, .4, 1.])
print(predict(model, query, baseline))                # inactive: [0.4 0.4 0.4 1. ]
print(np.round(predict(model, query, baseline, enabled=True), 4))
# [0.5193 0.2915 0.4 1.]  odd up, even down, unsupported band 4+ and endpoint 1 unchanged

# Explicit context, when supplied, is honored row by row: rows outside the population keep
# their baseline exactly and cannot be shifted by other rows in the same batch.
context = pd.DataFrame(dict(prior=1, left=1, origin=[3, 1, 3, 3], mask=[4, 1, 4, 4],
                            period=[0, 0, 2, 0], inning=[0, 0, 0, 4]))
print(np.round(predict(model, context, np.full(4, .4), enabled=True), 4))
# [0.5193 0.4 0.4 0.4]  only the third-alone regulation row moves
```

Notes: `cutoff_year` must be an integer (`2025` or `2025.0`); fractional, non-finite, bool or string cutoffs raise `ValueError` instead of being truncated. Rows with `year >= cutoff_year` are dropped before any validation or counting. Past rows are then validated and restricted to the assigned population: lone runner on third (`origin == 3`; `mask == 4` where an optional `mask` or `s` column is supplied, missing values meaning unknown) in regulation (`period` 0–1, `inning` 0–3). Other origins (1–2), other masks, extra periods and extra innings are excluded explicitly, never fitted, and counted in `counts` as `excluded_origin`, `excluded_state`, `excluded_period`, `excluded_inning` (first failing reason, in that order); `trained` counts the fitted rows. Contradictory supplied states raise `ValueError`: `s != 8*outs + mask`, a mask without a runner on the origin base, `origin` outside 1–3, `mask` outside 0–7, `outs` outside 0–2, `s` outside 0–23. Bands without both parities return `beta = 0` with status `one_parity` or `empty`. Because there is no intercept, a band whose past rows are all attempts or all non-attempts is not identified and returns `beta = 0` with status `one_outcome`, even when both parities are present; a later-season row cannot change that. In each of these cases `predict` returns the baseline bit for bit. `predict` honors explicit context when present: if the query has any of `origin`, `mask`, `outs`, `s`, `period`, `inning`, a row whose known context is outside the population (origin ≠ 3, mask ≠ 4, period outside 0–1, inning outside 0–3) returns its baseline bit for bit, and malformed or contradictory context raises `ValueError` (same checks as `fit`). Absent columns or missing values are unknown and do not block the offset, so the minimal `prior`/`left` interface still works; with that interface the caller remains responsible for applying it only to third-alone regulation decisions. Each output row depends only on its own query row. The inactive path never reads the query. Missing `prior` or `left` in a query backs off to the baseline. Invalid values (negative prior, left outside 1–12, non-binary labels, baseline outside the open interval in training, duplicate D) raise `ValueError`.
