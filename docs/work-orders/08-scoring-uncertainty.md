# [08/09] Propagate player uncertainty through paired match draws

**GitHub-only implementation assignment.** Commit directly to `agent/08-scoring-uncertainty`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/scoring_uncertainty.py`
- `tests/test_scoring_uncertainty.py`
- `docs/work-orders/08-scoring-uncertainty.md`

## Objective and boundary

Build an opt-in deterministic sampler of logit increments and summarize precomputed match outcomes. Read joint_advance.fit, runner_seeds.replicate, second.synchronized and conditional.identity_key. No simulator edits. This is an independent diagonal Gaussian approximation to MAP uncertainty, not full Bayesian posterior sampling. Do not claim to model pitcher/team correlation. No raw history or training step here.

## Required API

- sample(effects, game_id, draw_ids, seed, enabled=False, scale=1.0) -> (ordered_keys, float64 array of shape (n_draws,n_levels)). Accept unique (field,entity_id) rows with delta and sd in logit units from tasks 04–06. Fields batter, runner, pitcher, opp. Use synthetic frames only. Stable order and documented integer codes. Reject duplicate keys, nonfinite means, negative or nonfinite scales/SD and malformed seeds or draw IDs. Return exact MAP deltas without RNG when disabled or scale=0. Zero SD columns stay exact.
- In enabled mode draw delta + scale*sd*z once per (seed, game_id, draw_id, field, entity_id), reusing that value on every appearance for the same player in the same simulated match. Use explicitly keyed deterministic substreams, without Python hash, global RNG, thread IDs or ordering dependence. Show invariance to adding an unrelated entity and splitting work into chunks. Use bounded batches suitable for lineup-sized inputs. Do not alter the match seed sequence. Map missing keys to zero effect by explicit policy. Document why uncertainty belongs on logits and why summing independently sampled offensive and defensive terms is approximate.
- apply(baseline, gathered_deltas) -> expit(logit(p)+sum of increments across fields) with exact endpoints. Baseline excludes those same effects. summarize(probabilities, outcomes) accepts a rectangular (posterior draws, inner match replications) binary outcome matrix and one conditional probability per draw. Return mean probability, 5/50/95 percentiles across probabilities, between-draw variance and mean within-draw Monte Carlo variance of the conditional mean. Label quantiles as simulation summaries. Document treatment of a single draw and one inner replication. Do not report intervals from quantiles of individual binary wins.

## Acceptance examples

Use player 101 twice in one lineup, a pitcher also numbered 101, two fixtures and shuffled draw IDs. Check reuse and namespace separation. For 10,000 keyed draws of mean .2 and SD .3, check empirical mean and SD within .02 of targets. For probabilities [.2,.8] the mean is .5. Test chunking, unknowns, no double application of delta, disabled identity, exact agreement with a hand-computed probability and non-mutation of global RNG. Include an example of a paired MAP versus uncertainty experiment with fixed match seeds.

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
python -m unittest discover -s tests -p test_scoring_uncertainty.py
```

## Usage (implemented)

Module `pesisresearch.scoring_uncertainty`. Field codes: batter=0, runner=1, pitcher=2, opp=3; keys are ordered by (code, entity_id).

- `sample(effects, game_id, draw_ids, seed, enabled=False, scale=1.0) -> (ordered_keys, values)` with `values.shape == (len(draw_ids), len(ordered_keys))`. Row r belongs to `draw_ids[r]`.
- `gather(ordered_keys, values, rows, fields=FIELDS, missing="zero") -> (n_draws, n_rows, n_fields)`. Missing IDs (None/NaN/pd.NA) and the sentinel 0 always contribute zero. Valid unknown IDs contribute zero, and `missing="raise"` rejects them. Invalid IDs raise under either policy.
- `apply(baseline, gathered_deltas)` sums the last axis on the logit scale. Endpoints 0/1 and zero totals return the baseline exactly.
- `summarize(probabilities, outcomes)` takes one conditional probability per posterior draw and a (draws, inner replications) binary matrix.
- `normals(seed, game_id, draw_ids, codes, entity_ids, batch=None)` and `table(effects)` are the keyed normal generator and the validated effects table.

Notes:
- **Identifiers (round 2):** `table` and `gather` parse IDs value by value, never through a float array, so adjacent large IDs such as 2**53 and 2**53 + 1 stay distinct.
  - Accepted: integers (NumPy, Python, pandas nullable `Int64`/`UInt64`), decimal digit strings (`"101"`), and integral float64 values below 2**53. Nonzero low-precision float IDs are rejected; an already-rounded float32 cannot recover the original player.
  - Rejected with `ValueError`: booleans, fractions (`1.9` is no longer truncated to 1), non-finite floats, floats at or above 2**53, malformed strings (`"abc"`, `"1.5"`, `""`, `"-7"`), other objects, negatives and values at or above 2**63.
  - `table` also rejects missing values and 0. `gather` validates every requested column before any lookup, and also validates `ordered_keys` (known field, positive ID, no duplicates).
  - The random stream is unchanged.
- **Approximation:** each draw is `delta + scale*sd*z`, with an independent z per (seed, game_id, draw_id, field, entity_id). This is an independent diagonal Gaussian approximation around the MAP estimate, not posterior sampling. Pitcher/defense and runner/batter correlations are ignored, so summing independently drawn offensive and defensive terms is approximate.
- **Why logits:** the fits are additive and their curvature is measured on logits. Logit draws keep probabilities in (0, 1) without clipping and compose by addition.
- **Keyed streams:** SplitMix64 hash chain with a domain tag, mapped through the exact inverse normal CDF. There is no Python `hash`, global RNG, Generator, thread or order dependence. Results do not change when unrelated entities are added, draw IDs are shuffled, or draws or batches (`BATCH` cells) are split. The match seed sequence is never touched.
- **Summaries:**
  - `q05/q50/q95` are linear quantiles of the per-draw probabilities. They are simulation summaries, not intervals for single binary wins.
  - `between_var` is `var(probabilities, ddof=1)`.
  - `within_mc_var` is the mean of `var(row, ddof=1) / R`.
  - With one draw, `between_var` is NaN and every quantile equals that single probability.
  - With one inner replication, `within_mc_var` is NaN.
  - When the probabilities are the row means, `between_var` still includes Monte Carlo noise of about `within_mc_var`.

Runnable example (from the repository root, `PYTHONPATH=src python example.py`). It runs a paired MAP-versus-uncertainty experiment with fixed match seeds on a toy synthetic match:

```python
import numpy as np
import pandas as pd
from pesisresearch.scoring_uncertainty import sample, gather, apply, summarize

# Synthetic upstream output (tasks 04-06 style): logit delta and diagonal Laplace sd.
effects = pd.DataFrame(dict(field=["batter", "batter", "pitcher", "opp"],
                            entity_id=[101, 7, 101, 3],
                            delta=[0.3, -0.2, -0.1, 0.05], sd=[0.4, 0.1, 0.2, 0.0]))
# One lineup: batter 101 appears twice; pitcher 101 is a different player. 404 is unknown.
rows = pd.DataFrame(dict(batter=[101, 7, 101, 404], runner=[0, 0, 0, 0],
                         pitcher=[101] * 4, opp=[3] * 4))
baseline = np.array([0.30, 0.25, 0.35, 0.30])  # excludes the same player effects

keys, values = sample(effects, game_id=77, draw_ids=[3, 0, 2, 1], seed=42, enabled=True)
print(keys)
print(np.round(values, 4))
p = apply(baseline, gather(keys, values, rows))  # (draws, rows)
print(np.round(p, 4))

def match(p_score, match_seed, reps=500):
    """Toy match. The match seed is fixed per draw and identical in both arms."""
    u = np.random.default_rng(match_seed).random((reps, 2, 8))
    return ((u[:, 0] < p_score).sum(1) > (u[:, 1] < 0.3).sum(1)).astype(int)

draws = range(50)
seeds = [1000 + d for d in draws]
for name, enabled in (("MAP", False), ("uncertainty", True)):
    keys, values = sample(effects, 77, draws, seed=42, enabled=enabled)
    p = apply(baseline[0], gather(keys, values, rows.iloc[[0]]))[:, 0]
    wins = np.array([match(pi, s) for pi, s in zip(p, seeds)])
    s = summarize(wins.mean(1), wins)
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
```

Output (Python 3.10.20, NumPy 1.24.4, pandas 1.5.3, SciPy 1.10.1):

```text
(('batter', 7), ('batter', 101), ('pitcher', 101), ('opp', 3))
[[-0.2532  0.4982  0.0599  0.05  ]
 [-0.1885 -0.247  -0.2787  0.05  ]
 [-0.3994  0.2057 -0.5072  0.05  ]
 [-0.279   0.5044  0.0206  0.05  ]]
[[0.4405 0.2241 0.4973 0.3236]
 [0.2103 0.1801 0.2507 0.2543]
 [0.25   0.124  0.2951 0.2134]
 [0.4323 0.213  0.489  0.315 ]]
MAP {'n_draws': 50, 'n_inner': 500, 'mean': 0.4904, 'q05': 0.4549, 'q50': 0.492, 'q95': 0.5213, 'between_var': 0.0004, 'within_mc_var': 0.0005, 'label': 'simulation summary across posterior draws; not an interval for single wins'}
uncertainty {'n_draws': 50, 'n_inner': 500, 'mean': 0.5071, 'q05': 0.2375, 'q50': 0.537, 'q95': 0.7431, 'between_var': 0.0266, 'within_mc_var': 0.0004, 'label': 'simulation summary across posterior draws; not an interval for single wins'}
```

Rows 1 and 3 share batter 101's value in each draw, and the unknown batter 404 contributes zero. The MAP arm's `between_var` (.0004) is pure match Monte Carlo noise, comparable to `within_mc_var`. These are toy synthetic numbers, not evidence about the model.


## Review against main bdac1e3: opt-in historical uncertainty protocol

This revision keeps the existing public signatures and ordinary keyed streams. Regression
checks prevent mixed boolean/integer draw IDs from being silently coerced, malformed public
normal-generator keys and batch sizes, duplicate fields/columns, low-precision ID aliasing,
complex-valued inputs, accidental non-boolean activation and nonfinite sampled effects. The
largest 53-bit midpoint can round to exactly 1; clamp only that endpoint to the next
representable value below 1 before the inverse CDF. All other uniform-to-normal mappings
are unchanged. Domain separation is a construction, not a proof of collision-free hashes.
A zero or absent identity remains a neutral increment relative to the parent, not a
claim that an unobserved player has no uncertainty.

### Parent, estimand and comparisons

Keep the frozen TrackRun2 control. Main's `finish_study.runner_models(...)[RUNNER]`
(M3a) fits the runner residual after M1. Its `scoring_runner.effects(model)` exports field,
entity_id, delta and sd in the required units (plus support and prior metadata). Start with
**M3a MAP vs M3a-U**, varying the runner effect only, with the original eligible
confirmed-attempt cohort, preseason fit cutoff, and M1 transition/attempt/owner rules.
Use the local M4t adapter only as a separate exploratory comparison: first vary its defense
term while holding the runner at MAP, then vary both as a separate sensitivity.
Keep M4p/M4j as optional secondary arms; do not promote them based on conditional
event or historical bankroll results. Use the already-fitted fold-specific effect tables;
do not re-estimate effects using target-season games. Restrict each effects frame to the
fields actually present in that parent and unique (field, entity_id) pairs. Never stack
separately fitted defense arms or apply the same MAP twice.

The primary sampler is independent diagonal Gaussian around the fitted MAP, using
the curvature SDs, not an exact Bayesian posterior. A joint pitcher-team fit supplies
inverse diagonal curvature rather than marginal SDs; the joint covariance is especially
important for nested pitchers and defenses. As a sensitivity, compare scales 0, .5 and 1
with identical normal keys and match seeds. These are predeclared approximations,
not tuned hyperparameters. No uncertainty for unfitted IDs; report that limitation plus the
support fraction, number of sampled levels and counts of unknown or missing identities
per fold. A draw keyed by game is a separate approximate marginal predictive world for
that fixture; it is **not** a coherent posterior season draw shared by the same player
across fixtures. Do not compute a season-wide parameter-risk or bankroll credible
interval from these independent per-fixture draws.

### Local adapter and deterministic paired schedule

Current main `finish_study.simulate` sends the M1 grid and M3a runner lookup to
`second.synchronized` and `conditional.games`. The latter currently takes a
fixture/side-specific static `runner_odds` array with 13 owners including unknown.
It needs a draw-indexed extension locally (not in this PR). Where the engine accepts
a scoring attempt, use the sampled runner's **total** logit increment in place of its
MAP increment (the existing runner-odds multiplier is exp(-delta); unknown owner
must remain 1). Do not sample anew at an appearance, enter a draw in another
transition, change the existing decision, or use labels or final lineups at inference.
For a defense sensitivity use the projected opponent identity and the analogous
conditional success grid or per-draw offset. If parent p already includes the MAP term,
apply only sampled-minus-MAP perturbation; if parent p excludes it, apply the
sampled total once. Off/scale-zero must take the original static MAP path to avoid any
round-off or RNG changes.

Use a rectangular D=100 outer x R=100 inner schedule (10,000 match paths per
fixture/stream as in #30) as an initial paired test. Within a stream, for absolute
trial index r in [0,10000), hold one player-effect sample fixed for all R consecutive
inner paths with outer index d=r//R. Pass draw_id=stream*D+d to sample with
a fixed, separately recorded uncertainty seed (e.g. 842). Do not use the same
draw ID on all four streams or reset it when chunking. Draw selection must be
independent of the realized game path. Use canonical game_id, not fixture array
index, for the parameter key. The match seed for fixture index k is still
100000000 + stream*40000000 + (year-2023)*10000000 + k*10000 + r,
as defined by the main engine. Preserve fixture order and the full trial stride when
running batches. Do not call synchronized with a shorter trial count and assume the
same seeds. The identity substream and original match seed schedule remain unchanged.

Synthetic example of the adapter's keyed effect lookup (no simulator):
```python
import numpy as np
import pandas as pd
from pesisresearch.scoring_uncertainty import sample, gather, apply

fold_effects = pd.DataFrame(dict(field=["runner"], entity_id=[101], delta=[.2], sd=[.3]))
keys, map_values = sample(fold_effects, 77, [0, 1], 842)
_, sampled = sample(fold_effects, 77, [0, 1], 842, enabled=True)
rows = pd.DataFrame(dict(runner=[101, 101, 0]))
m = gather(keys, map_values, rows, ["runner"])
u = gather(keys, sampled, rows, ["runner"])
p0 = np.array([.4, .4, .4])  # excludes runner
np.testing.assert_array_equal(u[:, 0], u[:, 1])
np.testing.assert_array_equal(u[:, 2], 0.)
np.testing.assert_allclose(apply(p0, u), apply(apply(p0, m), u-m), atol=1e-15)
```

Local prerequisite commands (PowerShell, from checkout with this PR applied to the
current main in a disposable worktree):
```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -p test_scoring_uncertainty.py -v
python -m unittest discover -s tests
# Only if original pinned M3a snapshots are unavailable:
foreach ($k in 0,1,2,3) {
    python -m pesisresearch.finish_study --matches --enable-success --stream $k
    python -m pesisresearch.finish_study --matches --enable-success --batter --stream $k
    python -m pesisresearch.finish_study --matches --enable-success --batter --runners --stream $k
}
python scripts/compare_batter.py --runners
```
The commands reproduce the existing MAP parents, not an uncertainty driver.
Use pinned parent input hashes, original 900 fixtures across 2023–26 and historical
2025–26 prices. Verify byte-identical inactive, scale-zero scores, counters and
forecast arrays for every season; verify repeatability and whole fixture versus chunk
execution with the same keys (compare within identical numerical environment).
Run MAP and M3a-U on all four streams, comparing pooled and per-year log loss,
Brier, accuracy, AUC, calibration, paired match-date intervals, and score/opportunity
diagnostics. Average predictions within fixture first. Use the existing historical
442-priced-match grid as a secondary descriptive comparison, not model selection.

For each fixture/stream collect a D x R binary outcome matrix and the conditional
probability estimates (row means); call summarize. When row means are used,
between_var includes within-row Monte Carlo noise. Report both raw between_var and
within_mc_var, and optionally max(0, between_var - within_mc_var) as a noisy
method-of-moments variance diagnostic (not a guaranteed unbiased truncated
estimate). The 5/50/95 quantiles of finite-R row means also include inner Monte Carlo
noise. For a prespecified subset of fixtures repeat at higher R with independent
inner seed ranges and report stability; do not claim credible intervals from noisy
row means or quantiles of binary wins. One draw or one inner replication leaves
the respective variance unidentified (NaN). The frozen MAP comparison should show
between-draw variance comparable to inner Monte Carlo variance, not parameter
variation.

All historical and full pinned-environment checks remain pending. The separate
#27 structural diagnostics must not be changed by this experiment. No production
default or simulator file is changed by this PR.

## Round 4: isolated M3a-U match adapter and historical CLI

The runner-only adapter is now implemented without changing `conditional.py`,
`second.py`, or any existing simulator default. The branch includes the
current main at bdac1e3 to test the actual M3a interface. The previous section's
requirement for a draw-indexed engine extension is satisfied instead by grouping
**complete** paired matches in an isolated adapter. For M3a (rule 0), each
replication reseeds the engine and identity counter with the absolute fixture
trial seed. A call to `conditional.games(R, first + k*D*R + d*R, ...)` on just
fixture k therefore uses the exact original seed subrange, and holds the
runner's sampled odds table constant for all R paths. No random calls are
added inside a match, no old MAP is stacked on the sample, and no new control
flow is introduced into the engine. This is deliberately not a general
adapter for later rotation rules, which use local replication parity.
The adapter only accepts the current M3a keyword subset.

`runner_uncertainty.prepare` validates the fixture IDs, lineups, effect table
and schedule, computes fixture-keyed total runner logit samples, then uses
the existing `exp(-delta)` lookup with unknown owner 12 exactly one. It
rejects other effect fields; M4 defense and pitcher uncertainty remain
separate future experiments. It reports known lineup slots (not a guarantee
of known owners at each simulated attempt). `simulate` checks the supplied
parent odds exactly before running. Off or zero scale calls the original
`second.synchronized` and returns its arrays unchanged. Optional
`map_diagnostics=True` additionally groups the static paths to get row
means, asserts exact five-column score parity and counter parity within
floating accumulation tolerance, and still returns the original MAP arrays.
Active grouped scores reconstruct integer counts before dividing by the full
trial budget. Counters can differ at roundoff scale because sums are regrouped.
The grouped method calls the existing engine D times per fixture, so measure
runtime locally; it may be slower than a future compiled outer-index extension.

The historical CLI uses the unchanged `finish_study.simulate` path through a
scoped hook, verifies the named archived M3a effects and annual forecasts,
uses the same fixture order, prior folds and runner identity rules, and
records the immutable parent/inputs in a new local Snapshot. It aborts on
mismatched archived parent effects, scores, tracking input hashes or
odds/settings. A private pinned archive layout may need local adjustment;
the driver was not executed against private files. It writes MAP, scale .5
and scale 1 forecasts, structure and settlement outputs, and per-fixture
outer-draw integer win counts with conditional summary statistics.
`conditional_summary` calculates within-inner MC variance from binomial
counts as p*(1-p)/(R-1); it equals the binary-matrix formula in
`scoring_uncertainty.summarize`. The outer sample variance is noisy;
neither the quantiles nor the truncated difference are credible intervals.

### Local commands (pinned Python 3.10 environment)

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -p test_scoring_uncertainty.py -v
python -m unittest discover -s tests -p test_runner_uncertainty.py -v
python -m unittest discover -s tests -p test_finish_study.py -v
python -m unittest discover -s tests

# Substitute the four explicit RunnerFinishN snapshot directory names
# recorded in the existing RunnerComparison manifest (not arbitrary latest).
$comparison = "RunnerComparison_PINNED"
$parents = @("RunnerFinish0_PINNED", "RunnerFinish1_PINNED", "RunnerFinish2_PINNED", "RunnerFinish3_PINNED")
foreach ($k in 0,1,2,3) {
    python -m pesisresearch.runner_uncertainty_study --comparison $comparison --require-odds --parent $parents[$k] --stream $k --outer 100 --inner 100 --uncertainty-seed 842
}
# Substitute the four completed RunnerUncertaintyN snapshot names printed above.
python -m pesisresearch.runner_uncertainty_study --comparison $comparison --require-odds --compare RunnerUncertainty0_PINNED RunnerUncertainty1_PINNED RunnerUncertainty2_PINNED RunnerUncertainty3_PINNED
```

Use the same frozen RunnerComparison folder name throughout. Pooling checks the parent manifest hashes, archived control forecasts, and source fingerprints. The priced workflow checks for local odds before simulating. Omit --require-odds only for forecast-only work.

All four streams must share the same schedule and 900 fixtures. The comparison
averages fixture probabilities before metrics and settlement and retains
per-stream metrics, paired date intervals and per-stream settlement. The
MAP arm incurs both a static replay and a grouped replay; together with the
two uncertainty scales this is 144 million match paths across four streams.
The grouped MAP decomposition is useful for estimating the Monte Carlo floor.
Record the wall time and complete-case coverage, and repeat the variance
diagnostic with larger inner replication on a predeclared subset before
interpreting the variance. Inference is retrospective; a keyed sample is not
a coherent posterior season sample. Do not select by bankroll. Private
historical validation, compiled-engine parity, and timing remain pending.

The new adapter tests use a deterministic fake paired backend for seed and
group invariance and have an additional compiled-engine test using the
existing synthetic M3a fixture. That test must pass in the pinned local
environment before accepting any historical run.
