# [04/09] Estimate hierarchical batter effects on scoring success

**GitHub-only implementation assignment.** Commit directly to `agent/04-scoring-batter`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/scoring_batter.py`
- `tests/test_scoring_batter.py`
- `docs/work-orders/04-scoring-batter.md`

## Objective and boundary

Estimate the batter's incremental contribution to conditional scoring from third, beyond the supplied context forecast. Use field batter and default prior_sd=.25. The adapter receives training batter IDs already matched to the actual historical play. At query time use the announced or simulated batter, including jokers. Treat slots 10–12 as positions, never player IDs. Keep attempt propensity, runner, pitcher and team effects out of this PR.

## Shared estimation interface for tasks 04–06

Implement fit(history, cutoff_year, ...) -> model, effects(model) -> DataFrame and predict(model, query, baseline, enabled=False) -> float64 probability vector. Use D, year, attempt_y, success_y, baseline_p and the named entity fields below. Condition on confirmed attempts with a binary success, dropping holds and unknowns with counts. Training baseline_p is an injected strictly interior, chronological conditional success probability from the parent model. Synthetic tests supply it directly. The new effect enters once on the logit scale. Never add absolute player probabilities to the existing HB3 rate.

For a single field use independent zero-mean Gaussian group intercepts with a shared fixed prior SD. Maximize the summed Bernoulli log likelihood with offset logit(baseline_p) minus sum(b²)/(2 SD²). Use stable float64 expit and logaddexp. Document as hierarchical MAP with approximate uncertainty, not posterior sampling. Report convergence, gradients and finite prior scales. Use uncentered effects with no new global intercept. For each fitted level report field, entity_id, n, hits, delta (MAP logit increment), sd (inverse square root of diagonal penalized curvature), prior_sd. For the joint fit clearly label the diagonal approximation. Unknown or absent IDs contribute zero to point prediction. Return the exact baseline for inactive, zero-effect and unsupported cases, preserving boundary probabilities. Reject malformed IDs. Do not silently cast large IDs through float32.

See joint_advance.fit, design and predict for conventions. That fit estimates context and an intercept, so using it unchanged would alter the comparison. Reuse compatible helpers only. Do not touch joint_advance.py. Include a numerical gradient or independent objective check and deterministic synthetic examples with distinct keys. Verify no-history, all-success, all-failure, rare/common, query order and post-cutoff invariance.

## Acceptance examples

Use a constant .5 baseline. With otherwise identical exposures, batter 101 has 8/10 successes, 102 has 2/10, and 103 has 80/100. Expect equal and opposite deltas for 101 and 102, and a larger positive delta with smaller uncertainty for 103. An unseen batter inherits .5. Give one player two different announced slots and demonstrate the same residual at equal baseline. Exclude missing training batter identities with an explicit count. Confirm that .8 expected probability and exactly 8/10 actual produces zero shift. Include a table-to-lineup gather example preserving [game, side, slot] order.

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
python -m unittest discover -s tests -p test_scoring_batter.py
```

## Implementation and usage

Implemented in `src/pesisresearch/scoring_batter.py` with tests in `tests/test_scoring_batter.py`.

```python
fit(history, cutoff_year, prior_sd=0.25, maxiter=200, strict=True) -> dict
effects(model) -> DataFrame[field, entity_id, n, hits, delta, sd, prior_sd]
predict(model, query, baseline, enabled=False) -> float64 ndarray
increments(model, ids) -> float64 ndarray shaped like ids
lineup(model, line, keys, slots=SLOTS) -> float64 ndarray [game, side, slot]
shift(baseline, delta) -> float64 ndarray
```

Fitting is hierarchical MAP with a Laplace SD, not posterior sampling. One batter field with independent N(0, prior_sd²) intercepts enters once on the logit scale with offset logit(baseline_p). The effects are uncentred, and no global intercept is added. With a single one-hot field the penalised Hessian is exactly diagonal, so `sd` is the full Laplace marginal SD at the MAP. The problem separates by batter and is solved by vectorised step-halving Newton iterations with a gradient tolerance. The model reports `converged`, `gradient` (max absolute summed gradient), `iterations`, `objective` (penalised log posterior) and `counts`. Rows with `year >= cutoff_year` are removed before any other validation or learning. Exclusions are counted in this order: `future`, `not_lone_third` (origin ≠ 3, or mask ≠ 4 when a `mask` column exists), `hold`, `unknown_attempt`, `unknown_success` and `missing_batter`.

Runnable example (from the repository root with `src` on `PYTHONPATH`):

```python
import numpy as np
import pandas as pd
from pesisresearch import scoring_batter as sb

# Confirmed attempts by a lone runner on third (origin 3, mask 4) with an injected baseline.
spec = [(101, 8, 10), (102, 2, 10), (103, 80, 100)]
rows = [dict(batter=b, success_y=int(k < hits)) for b, hits, n in spec for k in range(n)]
history = pd.DataFrame(rows)
i = np.arange(len(history))
history = history.assign(
    game_id=1 + i // 8, period=(i // 4) % 2, inning=i % 4, turn=0, appearance=1,
    origin=3, mask=4, year=2024, attempt_y=1, baseline_p=0.5,
)
# A hold and a missing batter are excluded with counts.
history.loc[len(history)] = dict(batter=101, success_y=np.nan, game_id=900, period=0, inning=0,
                                 turn=0, appearance=1, origin=3, mask=4, year=2024,
                                 attempt_y=0, baseline_p=np.nan)
history["batter"] = history.batter.astype(object)
history.loc[len(history)] = dict(batter=None, success_y=1, game_id=901, period=0, inning=0,
                                 turn=0, appearance=1, origin=3, mask=4, year=2024,
                                 attempt_y=1, baseline_p=0.5)

model = sb.fit(history, cutoff_year=2025)
print(sb.effects(model).round(4).to_string(index=False))
print(model["counts"])
print(model["converged"], f"{model['gradient']:.1e}", model["iterations"])

query = pd.DataFrame(dict(batter=[101, 102, 103, 999, None], slot=[3, 3, 11, 5, 7]))
baseline = np.array([0.5, 0.5, 0.5, 0.5, 1.0])
print(sb.predict(model, query, baseline, enabled=True).round(4))
print(sb.predict(model, query, baseline, enabled=False))

# Mixed states: with context columns only regulation lone-third rows (origin 3, mask 4,
# period 0-1) shift; other rows keep the parent forecast exactly.
grid = pd.DataFrame(dict(batter=103, origin=[3, 1, 3, 3], mask=[4, 1, 4, 5], period=[0, 0, 2, 1]))
print(sb.predict(model, grid, np.full(4, 0.5), enabled=True).round(4))

# Table-to-lineup gather in [game, side, slot] order (slots "10".."12" hold joker IDs).
line = pd.DataFrame(
    [dict(game_id=70, team="H", **{s: 900 + int(s) for s in sb.SLOTS}),
     dict(game_id=70, team="A", **{s: 900 + int(s) for s in sb.SLOTS})]
).set_index(["game_id", "team"])
line.loc[(70, "A"), "11"] = 103
delta = sb.lineup(model, line, [(70, "H"), (70, "A")])
print(delta.shape, delta[0, 1, 10].round(4), sb.shift(0.55, delta[0, 1, 10]).round(4))
```

Output (Python 3.10.20):

```text
 field  entity_id   n  hits   delta     sd  prior_sd
batter        101  10     8  0.1622 0.2326      0.25
batter        102  10     2 -0.1622 0.2326      0.25
batter        103 100    80  0.7522 0.1627      0.25
{'rows': 122, 'future': 0, 'not_lone_third': 0, 'hold': 1, 'unknown_attempt': 0, 'unknown_success': 0, 'missing_batter': 1, 'used': 120}
True 9.1e-14 4
[0.5405 0.4595 0.6797 0.5    1.    ]
[0.5 0.5 0.5 0.5 1. ]
[0.6797 0.5    0.5    0.5   ]
(1, 2, 12) 0.7522 0.7217
```

Deltas for 101 and 102 are equal and opposite. Batter 103 has a larger delta and a smaller SD. The unseen batter 999, the missing batter and the boundary baseline 1.0 return the baseline exactly. With an expected probability of .8 and exactly 8/10 successes, the delta is zero to within 1e-12. The same player in slots 3 and 11 gets the same logit residual at equal baselines. In the mixed-state query only the first row (origin 3, mask 4, period 0) changes.

Inference scope matches training. When a query supplies any of the context columns `origin`, `mask`, `period`, `inning` or `s`, `predict` shifts only rows with origin 3, mask 4, regulation period 0–1, inning 0–3 and s in {4, 12, 20} (s = 8 * outs + mask). Each column is checked only when supplied. Other rows, and rows with a missing value in a supplied context column, return the parent value exactly. Malformed context values raise ValueError (for example inning −1, s outside 0–23), as does an `s` that contradicts a supplied `mask` (s % 8) or `outs` (s // 8) on the same row; `outs` is read only for this check. A batter-only query, with none of these columns, is treated as already restricted to regulation lone-third attempts and every row is shifted. `lineup` and `shift` carry no state, so the caller applies `shift` only to the lone-third conditional success probability.

Local integration hook (maintainer-owned wiring, inactive by default): after `hitter.prepare` builds `keys`, call `delta = sb.lineup(model, self.line, keys)` once per season. When `enabled`, replace the conditional success probability `p` for the batter at `[game, side, slot - 1]` with `sb.shift(p, delta[game, side, slot - 1])`. Joker positions use the joker ID in columns "10".."12". With the feature off, or with zero deltas, `p` is unchanged bit for bit.
