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
