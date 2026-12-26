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

## Implementation and usage

`src/pesisresearch/simulation_bench.py` imports `conditional.choose` and `conditional.turn` and
never modifies them. The candidate `choose_candidate(intercept, slope, q, u)` is a branchless
form of `choose`: it runs a fixed ceil(log2(n)) bisection steps (a constant seven for 125 bins),
turns each branch into integer selects, and leaves the bounds unchanged once `left == right`. It
therefore visits exactly the same probes, evaluates the same `u < intercept[mid] + q * slope[mid]`
expression (no fastmath, no fused multiply-add, checked by a dedicated test) and returns the same
index for every input, including flat segments, the final-bin clamp, NaN and rows that roundoff
made slightly non-monotone. It stays experimental.

Public functions:

- `choose_candidate(intercept, slope, q, u) -> int` (njit), drop-in for `conditional.choose`.
- `lookup(intercept, slope, q, u, rows=None, candidate=False, chunk=None) -> int64 array` runs
  either kernel over `(rows, bins)` tables with `(n,)` `q`, `u` and optional row indices.
- `synthetic_tables(seed, rows=3132, bins=125, sparsity=0.6) -> (intercept, slope, confirmed)`,
  `synthetic_queries(seed, size, rows, pattern="scattered"|"repeated", hot=12) -> (rows, q, u)`,
  `edge_cases(bins=125)`, `turn_fixture(seed)` and `turn_batch(count, seed, base, joker, skip,
  theta, extra, probs, totals) -> (runs, cursor_sum)` (njit) build deterministic synthetic inputs.
- `correctness_checks(seed, size=20000) -> dict`, `run(seed=42, repeats=7, size=100000,
  turns=None, smoke=False) -> dict` and `main(argv=None)`.

Runnable example, from the repository root:

```bash
PYTHONPATH=src python -m pesisresearch.simulation_bench --smoke
PYTHONPATH=src python -m pesisresearch.simulation_bench --seed 42 --repeats 7 --size 100000
```

```python
import numpy as np
from pesisresearch.conditional import choose
from pesisresearch.simulation_bench import choose_candidate, lookup, synthetic_tables, synthetic_queries

intercept, slope, _ = synthetic_tables(42, rows=8)
rows, q, u = synthetic_queries(43, 5, 8, "repeated")
print(lookup(intercept, slope, q, u, rows))                  # baseline indices, int64
print(lookup(intercept, slope, q, u, rows, candidate=True))  # identical array
cdf = np.zeros(125); cdf[-1] = 1.0                           # all mass at the last bin
print(choose(cdf, np.zeros(125), 0.0, 0.0), choose_candidate(cdf, np.zeros(125), 0.0, 0.0))  # 124 124
```

The JSON contains versions, OS (no host name or paths), thread settings, the command, compile or
cache-load seconds kept apart from steady-state timings, raw nanosecond timings with median and
minimum, throughput, speed ratios, checksums, correctness checks and array memory costs. Inputs are
generated before timing, both kernels get an untimed warm pass, baseline and candidate share the
same compiled harness and alternate order each repeat, and every checksum is consumed and compared.

Workloads: `repeated` reuses 12 hot table rows in runs of 1-8 lookups, as a match reuses the few
(role, ability, outs) rows of its batters; `scattered` draws uniformly from the 3132 production-shape
rows (6.3 MB of tables). The whole-turn benchmark plays synthetic regulation halves through the
unchanged `conditional.turn` and counts first-base `choose` calls, so its saving is an Amdahl
estimate, not a measurement.

What the workload misses: lookups in the simulator are interleaved with `np.random` draws, joker,
skip and counter logic; `partition_draw`, the overridden-rate branch of `first_draw` and
`np.searchsorted` on the base CDF are untouched; the synthetic turn uses the plain `inning=4` path
without pressure, skills, matchups, tracking, inning policy, clock, late rows, `games()` or
`second.synchronized` threads; and synthetic tables differ from fitted ones in sparsity and hot rows.

Observed results (noisy shared 4-core machine, see the PR comment): branchless selects help when
the rows are cache-resident and hurt when they are not, because a branch predictor lets the CPU
speculatively prefetch the next probe while a select must wait for each load. Whole-turn impact is
about one percent or less because a synthetic half makes fewer than one first-base lookup. There is
no speed threshold in tests.

### Opt-in integration plan and rollback

1. Copy `choose_candidate` (with `_probe`) into `conditional.py` as `choose_branchless` and add a
   module constant `BRANCHLESS_CHOOSE = False`.
2. At the two call sites, `first_draw` (`return choose(...)` when the attempt rate is not
   overridden) and the pressure retry in `turn`, call
   `choose_branchless(...) if BRANCHLESS_CHOOSE else choose(...)`. Numba freezes module globals at
   compile time, so the off branch compiles to the current code.
3. Rollback switch: set `BRANCHLESS_CHOOSE = False`. Editing `conditional.py` invalidates its
   `cache=True` entries, so no stale compiled kernel survives.
4. Promotion requires end-to-end fixed-seed validation by the maintainer: `games()` and
   `second.synchronized` scores and audit slots must be byte-identical with the switch on and off
   for every rule level, seed range and branch, followed by a whole-match throughput comparison on
   real tables. The draw order and RNG stream are unchanged because the candidate draws nothing.
