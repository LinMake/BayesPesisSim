# [07/09] Trace where batting rotations lose opportunities

**GitHub-only implementation assignment.** Commit directly to `agent/07-rotation-exposure`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/rotation_exposure.py`
- `tests/test_rotation_exposure.py`
- `docs/work-orders/07-rotation-exposure.md`

## Objective and boundary

Explain how a simulator can reach three eligible batters too rarely yet reach one too often. This is diagnostic only. The published late-order study reports 5,540 observed vs 4,824 CleanClock turns at three remaining and 1,809 vs 2,692 at one. Use those as context only. Read order_clock.replay, late_order.history, late_report.diagnostics, conditional.turn and docs/studies/late-order.md. Do not edit the simulator. No fitting or year cutoff is needed for this audit.

## Required API

- trace(rows) -> DataFrame. Accept one row per (source, draw, A), all base states, with year, slot, runs, made, outs, s, end, and optional explicitly observed skip distance. source is observed or a model name. draw=0 for replay and distinct nonnegative IDs per simulation. Sort internally, validate contiguous appearances and restore key order. Reset for each source/draw/half. Never mix draws.
- Reconstruct current regular cursor, regular positions left, used joker mask, prior runs, gap, left before current batter after skips, and remaining capacity after the play. Follow the first-regular anchor, modulo-nine gaps, three single-use jokers and pair reset in order_clock.replay. Preserve joker usage across pairs. Distinguish third outs (outs+made>=3), winning_turn, exhaustion, pair extension, unresolved endings and continuation. A terminal code alone cannot prove a third out. Only use end on the final row of each half. Keep overlapping flags and an explicit precedence. Distinguish inferred skips from confirmed markers and unknown opening offsets. Flag contradictions and quarantine the affected suffix. No future rows in pre-turn counters.
- summarize(trace) -> (exposure, flows, exclusions). Include depths 1–12, zero support and blank rates, by source/year/inning. Report entered turns, distinct halves reaching a depth, first entries vs revisits, departures grouped by next depth or termination, jumps bypassing depth, pair resets, outs, scoring, joker-only states. Report raw counts and per-100-started-halves rates. Reconcile all entries and exits including censored boundaries. Keep draw weighting explicit. Supply a function comparing sources on matched fixture IDs, including omissions in inning four. Do not invent missing turns from aggregate CSVs.

## Acceptance examples

A clean [1..9,10,11,12] scoreless half yields left=12 down to 1, three joker-only turns and exhaustion. Slots [8,10,2] imply two skipped positions (9 and 1), including across a joker. With two runs on the last joker the next regular has nine positions, zero unused jokers. Test a simultaneous third out, repeated joker, occupied-base gap, inconsistent skip annotation, changed draw order, chase ending and one missing reply. Show an exact flow balance and a synthetic comparison attributing lost exposure to an earlier out vs a jump. Document which extra counters local integration needs.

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
python -m unittest discover -s tests -p test_rotation_exposure.py
```
