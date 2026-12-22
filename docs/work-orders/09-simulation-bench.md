# [09/09] Profile and optimize one simulation bottleneck safely

**GitHub-only implementation assignment.** Commit directly to `agent/09-simulation-bench`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/simulation_bench.py`
- `tests/test_simulation_bench.py`
- `docs/work-orders/09-simulation-bench.md`

## Objective and boundary

Build an isolated benchmark and one candidate optimization with exact equivalence evidence. Read conditional.choose, conditional.turn, conditional.games, second.synchronized and tests/test_order_clock.py. No fit or historical data. Keep the candidate in your module and leave production functions untouched. This avoids kernel conflicts while accuracy experiments run.

## Required deliverables

- A CLI runnable with python -m pesisresearch.simulation_bench --seed 42 --repeats 7 --size 100000. Include a small --smoke mode. Use only synthetic in-memory inputs. Print machine-readable JSON to stdout with versions, OS, thread settings, seed, sizes, raw timings, medians, throughput, speed ratio, correctness checks and array memory costs. Do not commit machine logs or identifying paths.
- Time at least two representative operations from conditional.py, including the inverse-CDF lookup and a complete synthetic regulation turn or small fixture batch. Use a compiled batch loop for hot kernels. Warm both Numba paths, separate compilation from steady-state timing, pre-generate inputs outside timed regions, alternate baseline/candidate order and consume checksums. Avoid fastmath and reassociation. Document what the workload misses about full simulation. No CI speed threshold.
- Implement one focused candidate, e.g. batched right-sided lookup for (n,125) intercept and slope arrays with (n,) q and uniforms. Reference conditional.choose, which compares u < intercept[mid]+q*slope[mid] and clamps to the last bin. Preserve scalar draw order, endpoints, flat segments and final-bin roundoff. Candidate must have a credible integration point in the existing scalar simulation. Include baseline and candidate under identical compiled harnesses. If no measurable gain, report that and keep it experimental. Distinguish microbenchmark speed from whole-match throughput.
- Use deterministic synthetic distributions, realistic repeated and scattered accesses and fixed seeds. No multiprocessing at import, shell commands, platform-specific paths, or changes to thread counts on import. Do not require perf, GPU or new packages. Report full comparison command and results in the PR comment. Local promotion requires end-to-end fixed-seed validation later.

## Acceptance examples

Compare all returned indices exactly on randomized valid mixtures, q=0/1, u=0, exact CDF knots, repeated zero-mass bins, nextafter(1,0) and a final CDF just below one. Include an explicit all-mass-at-last case. Require exact array equality across chunk sizes and input immutability. Smoke-test JSON keys and a small full-turn checksum with no wall-clock assertions. Provide a clear opt-in integration plan and rollback switch.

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
python -m unittest discover -s tests -p test_simulation_bench.py
```
