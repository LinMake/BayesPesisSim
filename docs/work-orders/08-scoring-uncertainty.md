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
