# [03/09] Estimate scoring success conditional on an attempt

**GitHub-only implementation assignment.** Commit directly to `agent/03-scoring-finish`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/scoring_finish.py`
- `tests/test_scoring_finish.py`
- `docs/work-orders/03-scoring-finish.md`

## Objective and boundary

Predict P(starting runner scores | confirmed attempt) on third alone. Keep the probability of attempting, holds and unresolved mass fixed. Read opportunity.labels, conditional.credit_tables, conditional.choose, scoring_attempt and joint_advance.LABELS. Accept a normalized DataFrame so this PR can be tested independently of 01.

## Required API

- fit(history, cutoff_year) -> model. Require D, year, outs, slot, attempt_y, success_y. Validate binary decisions. Keep only attempt_y=1 with known binary success. Holds with missing success and unclassified rows are excluded and counted. Reject success labels on holds. Include wounds and ordinary failed attempts in the denominator. No use of total runs as a label. Estimate Jeffreys global rate then beta-binomial posterior means by outs (strength 30) and (outs, role) (strength 50) where role=(slot-1)//3. Return alpha, beta, support and fallback path. Keep fixed strengths configurable.
- predict(model, query, baseline, enabled=False) -> float64 vector. Use parent for unseen roles, baseline for no history. Return only conditional success. Include an example of replacing versus disabling the estimate.
- mix(masses, failure_cdf, success_cdf, unchanged_cdf, q) -> (n,125) CDF. All CDFs are conditional normalized arrays from the same proposal. masses is (n,4) ordered other, hold, failure, success. unchanged_cdf is the pooled conditional distribution for other+hold. Combine (other+hold)*unchanged + (failure+success)*((1-q)*failure+q*success). Preserve within-class joint run and destination probabilities. Do not use the attempt-mode slope as the success slope. Validate shapes, finite values, monotonicity and unit mass. Handle zero attempted mass without dividing by zero.

## Acceptance examples

One score, one wound, one ordinary out and ten holds give one success in three attempts. Global mean=.375. Four point masses [.2,.3,.3,.2] with q=.8 give unchanged=.5, failure=.1 and success=.4. Put the three conditional atoms in distinct 125-bin destinations and recover those weights by differencing. Check q=0/1, original q restoring the parent distribution, contradictory labels, unknown contexts and archived CDF equivalence on synthetic inputs.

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
python -m unittest discover -s tests -p test_scoring_finish.py
```
