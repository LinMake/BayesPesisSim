# [06/09] Separate pitcher and defensive team effects on scoring

**GitHub-only implementation assignment.** Commit directly to `agent/06-scoring-defense`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/scoring_defense.py`
- `tests/test_scoring_defense.py`
- `docs/work-orders/06-scoring-defense.md`

## Objective and boundary

Estimate association of the opposing pitcher and defending team with the starting runner scoring on a confirmed attempt. Work with pitcher and opp. The historical adapter supplies the defensive team, never the batting team or a season-series number. The query uses a projected opposing pitcher and canonical opponent ID. The supplied parent includes any enabled offensive effects.

## Shared estimation interface for tasks 04–06

Implement fit(history, cutoff_year, ...) -> model, effects(model) -> DataFrame and predict(model, query, baseline, enabled=False) -> float64 probability vector. Use D, year, attempt_y, success_y, baseline_p and the named entity fields below. Condition on confirmed attempts with a binary success, dropping holds and unknowns with counts. Training baseline_p is an injected strictly interior, chronological conditional success probability from the parent model. Synthetic tests supply it directly. The new effect enters once on the logit scale. Never add absolute player probabilities to the existing HB3 rate.

For a single field use independent zero-mean Gaussian group intercepts with a shared fixed prior SD. Maximize the summed Bernoulli log likelihood with offset logit(baseline_p) minus sum(b²)/(2 SD²). Use stable float64 expit and logaddexp. Document as hierarchical MAP with approximate uncertainty, not posterior sampling. Report convergence, gradients and finite prior scales. Use uncentered effects with no new global intercept. For each fitted level report field, entity_id, n, hits, delta (MAP logit increment), sd (inverse square root of diagonal penalized curvature), prior_sd. For the joint fit clearly label the diagonal approximation. Unknown or absent IDs contribute zero to point prediction. Return the exact baseline for inactive, zero-effect and unsupported cases, preserving boundary probabilities. Reject malformed IDs. Do not silently cast large IDs through float32.

See joint_advance.fit, design and predict for conventions. That fit estimates context and an intercept, so using it unchanged would alter the comparison. Reuse compatible helpers only. Do not touch joint_advance.py. Include a numerical gradient or independent objective check and deterministic synthetic examples with distinct keys. Verify no-history, all-success, all-failure, rare/common, query order and post-cutoff invariance.

## Model contrasts

Support fit(..., mode="pitcher"|"team"|"joint", pitcher_sd=.20, team_sd=.20). Fit both effects together for joint using a sparse design and one penalized objective. Standalone modes provide isolated contrasts. Do not stack a joint fit on a pitcher-only baseline. Positive delta increases scoring probability for the offense. Document sign conversion for a prevention display. In joint training require both IDs. At prediction use any known component and zero for the missing part. Return explicit mode and field names, unique partners per pitcher/team, and counts of levels with only one partner. Explain non-identifiability and raise on convergence failures.

## Acceptance examples

Use a crossed two-pitcher, two-team design with 20 attempts per cell, .5 baseline and hits [[4,8],[12,16]]. Pitcher 1 and team 1 should each have the lower offensive delta. Reuse an integer across the two namespaces to ensure no collision. With one pitcher always paired with one team and successes above expectation, the two uncentered MAP increments split in proportion to prior variances. Test equal and unequal scales, known-team unseen-pitcher, both unknown, single-field modes and row permutation. Include an example preventing home/away ID inversion.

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
python -m unittest discover -s tests -p test_scoring_defense.py
```

## Implementation and usage

`src/pesisresearch/scoring_defense.py` implements the shared interface:

- `fit(history, cutoff_year, mode="joint", pitcher_sd=0.20, team_sd=0.20) -> dict`
- `effects(model) -> DataFrame` with columns mode, field, entity_id, n, hits, delta, sd, prior_sd, partners, sd_method
- `predict(model, query, baseline, enabled=False) -> np.ndarray` (float64)

Fields are `pitcher` and `opp` (defending team); mode `"team"` fits field `opp`. Training keeps rows with `year < cutoff_year` first; only then are keys, labels, IDs and context validated. It then keeps regulation rows (period 0–1, inning 0–3), lone-third starts (origin 3, mask 4 when a mask column is present) with `attempt_y = 1` and a known `success_y`. Extra-period or extra-inning rows are valid but excluded and counted, so they cannot change fitted levels, support or partners. Negative period/inning, non-positive appearance numbers, and a `success_y` on a hold or on an unknown `attempt_y` raise `ValueError` (consistent with work orders 04/05). `exclusions` counts the sequential stages rows, post_cutoff, past, non_regulation, not_lone_third, hold, unknown, missing_id, used. Joint training needs both IDs.

At prediction any known component is added and unknown or missing IDs add zero. Context columns are optional and gated independently: if the query supplies `origin`, `mask`, `period`, `inning` or `appearance`, a row with origin ≠ 3, mask ≠ 4, period > 1, inning > 3 or appearance < 1 keeps its exact baseline, whether or not the other context columns are present. A pitcher/opp-only query is treated as in scope.

Estimation is hierarchical MAP, not posterior sampling: damped Newton on the summed Bernoulli log likelihood with offset `logit(baseline_p)` minus `sum(b^2) / (2 SD^2)`, no global intercept and no centring. A fit raises `ValueError` if the largest absolute gradient stays above `GTOL = 1e-8` after 100 steps. The model reports `converged`, `iterations`, `gradient`, `objective` and `prior_sd`. `sd` is `1 / sqrt(diag(penalised curvature))` at the mode. This is exact Laplace in single-field modes and labelled `diagonal_laplace` in joint mode, where it ignores the pitcher-team correlation.

Sign: positive `delta` raises the offense's scoring probability. For a prevention display use `-delta`. A disconnected one-pitcher/one-team pair splits its total increment as `pitcher_sd^2 : team_sd^2`. For a team with multiple nested pitchers, the likelihood identifies only the pitcher-team sums, not the separate effects; the team increment divided by its prior variance equals the sum of its pitchers’ increments divided by their prior variance. Even with crossed pitchers, a component-wide shift from opposing team effects to pitcher effects leaves the likelihood unchanged; the priors anchor that shift. `partners` and `model["single_partner"]` flag such levels. If a `team` or `offense` (batting team) column is supplied, rows with `opp` equal to it are rejected as a home/away inversion.

Run from the repository root with `src` on `PYTHONPATH`. `tests/test_scoring_defense.py` executes this block.

```python
import numpy as np
import pandas as pd
from pesisresearch import scoring_defense as sd

# Crossed acceptance design: 2 pitchers x 2 defending teams, 20 confirmed attempts per cell,
# parent baseline .5. The integer 1 is both a pitcher ID and a team ID.
hits = {(1, 1): 4, (1, 2): 8, (2, 1): 12, (2, 2): 16}
history = pd.DataFrame(
    [
        dict(game_id=1000 * p + 100 * t + k, period=0, inning=1, turn=1, appearance=1, origin=3,
             year=2024, attempt_y=1, success_y=int(k < h), baseline_p=0.5, pitcher=p, opp=t)
        for (p, t), h in hits.items()
        for k in range(20)
    ]
)
model = sd.fit(history, cutoff_year=2025, mode="joint", pitcher_sd=0.20, team_sd=0.20)
print(sd.effects(model).round(4).to_string(index=False))
print(model["exclusions"], model["single_partner"], model["iterations"])

# Projected pitcher and canonical opponent for 2025 queries; 99 is unseen, None is unknown.
query = pd.DataFrame(dict(pitcher=[1, 99, None, 2], opp=[1, 2, None, 2]))
baseline = np.array([0.40, 0.40, 0.40, 1.0])  # parent probabilities, offense effects included
probabilities = sd.predict(model, query, baseline, enabled=True)
print(probabilities.round(4))
print(sd.predict(model, query, baseline))  # disabled: the exact baseline
```

Output:

```text
 mode   field  entity_id  n  hits   delta     sd  prior_sd  partners        sd_method
joint pitcher          1 40    12 -0.2291 0.1694       0.2         2 diagonal_laplace
joint pitcher          2 40    28  0.2291 0.1694       0.2         2 diagonal_laplace
joint     opp          1 40    16 -0.1147 0.1694       0.2         2 diagonal_laplace
joint     opp          2 40    24  0.1147 0.1694       0.2         2 diagonal_laplace
{'rows': 80, 'post_cutoff': 0, 'past': 80, 'non_regulation': 0, 'not_lone_third': 0, 'hold': 0, 'unknown': 0, 'missing_id': 0, 'used': 80} {'pitcher': 0, 'opp': 0} 3
[0.321  0.4278 0.4    1.    ]
[0.4 0.4 0.4 1. ]
```

These are synthetic fixtures and make no claim about historical model improvement.


## Review against main 86a8841: M4 defense experiment (historical pending)

The main-tree driver `pesisresearch.finish_study` already fits M3a as M1 context plus the
starting runner, with no batter increment. It does not expose a defense CLI or fitted defense
grid. Do not edit that driver on this PR. Local reviewer owns integration.

### Common population and contrasts

For each target season Y=2023–2026, keep the exact M3a confirmed-attempt cohort from
`finish_study.classify`: original tag and runner-record agreement, regulation, no continuation,
linked actors, usable evidence, no pickoff, and resolved success. Preserve its censoring exclusions.
Left-join projected defensive identities by the canonical appearance key D, validating one-to-one
cardinality and the batting/defending team mapping. Both historical and simulated IDs denote the
opposing pitcher and canonical defending team, not batting team or a season-series number. If
pitcher assignment is not known before the appearance, record it as missing; never backfill from
a later lineup or from a scoring event. Keep all original match fixtures, even if a defensive
identity is missing.

Build chronological parent probabilities before joining labels to the defense fit:
2021 uses .5 (cold start); for later training season S use M1 rates fit strictly before S
(`finish_study.fold`) plus the M3a runner effect from `runner_models(past, S)[RUNNER]`,
applied once with `scoring_runner.predict` to the historical starting runner. Do not use
M3b/batter offsets, a runner's eventual destination, or in-sample M3a probabilities fit through
Y-1 for earlier seasons. In a target-season simulation use the same parent as M3a, including its
pre-match baseline and runner state. The defense model cannot verify the provenance of injected
offsets; the reviewer must record source dates and assert cutoff invariance.

Primary isolation: fit **all three** modes on the identical eligible training rows with both IDs
known. Report native-coverage fits as secondary sensitivity only, because the single-field
modes naturally retain rows with the other ID missing. Compare event predictions on the same
confirmed held-out rows with both IDs known and also on the entire parent cohort (explicit
missing/unseen fallback; do not silently drop fixtures). Report exclusion counts per fold,
number of distinct pitcher and team IDs, partner counts, supported/unseen/missing IDs, and
joint single-partner counts. Partner counts are descriptive, not proof of identification.

| Arm | Offset | Enabled effect |
|---|---|---|
| M3a | M1 + runner | none |
| M4p | same M3a | pitcher |
| M4t | same M3a | defending team |
| M4j | same M3a | simultaneous pitcher + team |

Example using the crossed synthetic history in the preceding block:
```python
common = history.dropna(subset=["pitcher", "opp"])
q = pd.DataFrame(dict(pitcher=[1], opp=[1]))
for mode in ("pitcher", "team", "joint"):
    fit = sd.fit(common, 2025, mode=mode)
    print(mode, fit["n"], sd.predict(fit, q, [.4], enabled=True))
    np.testing.assert_array_equal(sd.predict(fit, q, [.4]), [.4])
```
For a local fold substitute the chronological training frame, use the same projected query
and parent probability in each arm, and write effect/support reports before simulating. Positive
delta means more offensive scoring. Apply the defense shift to the conditional success
probability exactly once, **after** the existing attempt choice, using the existing RNG draw.
Do not act on holds, unknown outcomes, non-lone-third states or non-regulation.
Keep both attempt/parity switches off. In joint mode never add a previously fitted pitcher-only
increment or an absolute player probability. Preserve existing baseline team/pitcher influences
in other transitions; this is a residual success effect, not a second application of those
baseline influences. Effects conditional on attempts are associations, not causal player skills.

### Reproduce the local parent and validation

From a disposable checkout of main with this PR's three files applied (never overwrite
private configuration or generated files), use the existing Python 3.10 project environment:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -p test_scoring_defense.py -v
python -m unittest discover -s tests
# Only if the pinned parent snapshots are not already complete:
foreach ($k in 0,1,2,3) {
    python -m pesisresearch.finish_study --matches --enable-success --stream $k
    python -m pesisresearch.finish_study --matches --enable-success --batter --stream $k
    python -m pesisresearch.finish_study --matches --enable-success --batter --runners --stream $k
}
python scripts/compare_batter.py --runners
python scripts/runner_summary.py
```

These are existing M3a reproduction commands, **not an M4 driver**. Follow
`docs/studies/finish-study.md` and `docs/studies/player-scoring.md` for private prerequisites;
verify exit codes and reuse pinned original parent manifests rather than selecting a newer
archive. A local extension of the simulator is required to run the four arms. Match all 900
fixtures, 10,000 trials each and streams 0–3 with seed 42 and 40M stream offsets. Verify exact
disabled probability, raw-score and counter parity before enabling any arm. Compare M4p/M4t/M4j
to M3a and TrackRun2, and M4j to each single effect, with same streams and fixtures. Average
within fixture before scoring, use paired match-day intervals, report log loss, Brier, AUC,
accuracy, calibration and worst season. Then repeat original structural and 442-priced-match
historical checks; report missing strata and exposure, do not select by retrospective profit.
The prior SDs are fixed at .20/.20 for the primary contrast; a different scale is a separate
sensitivity, not data-driven tuning. Joint diagonal SDs are not full marginal SDs; uncertainty
propagation is separate work (#28). All historical checks remain pending.

The #27 rotation-exposure PR is independent; its observed/simulated comparison requires
per-appearance trace rows or equivalent validated flow counters, not aggregate slot CSVs.
Do not invent missing turns or edit that branch under the current #26-only work order.
