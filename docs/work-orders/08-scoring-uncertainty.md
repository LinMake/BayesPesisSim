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
  - Accepted: integers (NumPy, Python, pandas nullable `Int64`/`UInt64`), decimal digit strings (`"101"`), and integral floats below 2**53.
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
