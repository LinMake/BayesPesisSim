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
