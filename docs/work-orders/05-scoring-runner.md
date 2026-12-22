# [05/09] Estimate hierarchical runner effects on scoring from third

**GitHub-only implementation assignment.** Commit directly to `agent/05-scoring-runner`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/scoring_runner.py`
- `tests/test_scoring_runner.py`
- `docs/work-orders/05-scoring-runner.md`

## Objective and boundary

Estimate an incremental effect for the runner who occupied third at the start of the appearance. Use field runner and default prior_sd=.35. Inject a parent probability already accounting for context and any enabled batter contribution. Keep that parent fixed. This is an association among classified attempts, not a causal speed estimate. Read runner_outcomes.link, runner_tracking.compile_lookup, conditional.track_owners and joint_matches.matchup_table.

## Shared estimation interface for tasks 04–06

Implement fit(history, cutoff_year, ...) -> model, effects(model) -> DataFrame and predict(model, query, baseline, enabled=False) -> float64 probability vector. Use D, year, attempt_y, success_y, baseline_p and the named entity fields below. Condition on confirmed attempts with a binary success, dropping holds and unknowns with counts. Training baseline_p is an injected strictly interior, chronological conditional success probability from the parent model. Synthetic tests supply it directly. The new effect enters once on the logit scale. Never add absolute player probabilities to the existing HB3 rate.

For a single field use independent zero-mean Gaussian group intercepts with a shared fixed prior SD. Maximize the summed Bernoulli log likelihood with offset logit(baseline_p) minus sum(b²)/(2 SD²). Use stable float64 expit and logaddexp. Document as hierarchical MAP with approximate uncertainty, not posterior sampling. Report convergence, gradients and finite prior scales. Use uncentered effects with no new global intercept. For each fitted level report field, entity_id, n, hits, delta (MAP logit increment), sd (inverse square root of diagonal penalized curvature), prior_sd. For the joint fit clearly label the diagonal approximation. Unknown or absent IDs contribute zero to point prediction. Return the exact baseline for inactive, zero-effect and unsupported cases, preserving boundary probabilities. Reject malformed IDs. Do not silently cast large IDs through float32.

See joint_advance.fit, design and predict for conventions. That fit estimates context and an intercept, so using it unchanged would alter the comparison. Reuse compatible helpers only. Do not touch joint_advance.py. Include a numerical gradient or independent objective check and deterministic synthetic examples with distinct keys. Verify no-history, all-success, all-failure, rare/common, query order and post-cutoff invariance.

## Additional API and safeguards

Implement owner_offsets(model, lineup_ids) -> float64 array with shape (games,2,13) for input (games,2,12). Map the 12 zero-based simulated owner indices to their announced IDs. Owner index 12 means unknown and must have zero increment, including on unresolved movements. The local adapter will use owners[2] for third base. Preserve side and game ordering. Do not peek at later bases, the eventual scorer or actual substitutes. Exclude missing or mismatched historical runner identities before fit. Do not substitute batter IDs.

## Acceptance examples

At .5 expected, runners 301 and 302 record 9/10 and 1/10 with the same batter. Effects must have opposite signs. Include a runner who appears in different slots over two games, a joker in slot 12 (owner index 11), missing ID and unknown owner 12. Permute lineups and verify mapped output follows. Test 1/1 vs 40/40 shrinkage and uncertainty, a hold with no success label, and a batter home run with no starting-runner attribution omitted upstream. Demonstrate a pure array lookup in a simulated third-alone state without reading replay files.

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
python -m unittest discover -s tests -p test_scoring_runner.py
```

## Implementation and usage

`src/pesisresearch/scoring_runner.py` implements the shared interface for the runner field only:

```text
fit(history, cutoff_year, prior_sd=0.35, strict=True) -> dict
effects(model) -> DataFrame[field, entity_id, n, hits, delta, sd, prior_sd]
predict(model, query, baseline, enabled=False) -> float64 (rows,)
owner_offsets(model, lineup_ids) -> float64 (games, 2, 13)
```

Helpers: `objective(delta, offset, y, index, prior_sd)` (penalized NLL and gradient, an
independent check), `increments(model, ids)` (logit increments, zero for missing or unseen),
`ids(values)` (exact int64 ID parsing; int, float64, pandas Int64/Float64 and object columns,
with NaN / None / pd.NA as explicit missing), `regulation(frame)` (regulation-scope mask),
`screen(history, cutoff_year)` and `logit`.

Hierarchical MAP with approximate uncertainty, not posterior sampling. With one field the
objective separates by runner, so a vectorized Newton iteration solves each level and `sd` uses
the exact (diagonal) penalized curvature. Training rows are `year < cutoff_year`, filtered
before any check. The first failing exclusion per row is counted in `model["exclusions"]` in
the order not_regulation (period > 1 or inning > 3, e.g. extra periods), not_third_alone
(origin != 3 or mask != 4), hold (attempt_y = 0), unknown_attempt,
unknown_success, missing_runner, runner_mismatch (`runner_check` differs, or the runner equals
the `batter`). Invalid inputs raise ValueError: missing columns, duplicate training D, a
success label without a confirmed attempt, labels other than 0/1/missing, a kept baseline_p
outside (0, 1), malformed or non-positive IDs, float32 IDs, non-integral years, non-whole or
negative training period / inning, a non-positive or non-whole training appearance and a
non-positive or non-finite prior_sd. All of these checks run only on rows with
`year < cutoff_year`, so later seasons cannot change or break an earlier fit.

In `predict`, when the query carries `period`, `inning` or `appearance`, rows outside
regulation (period 0-1, inning 0-3, appearance >= 1; missing values count as outside) keep the
exact baseline. Without those columns the scope is not explicit and does not restrict. No kept attempt is a valid fallback (`status`
"no_history") whose predictions equal the baseline.

Runnable example (from the worktree root):

```text
PYTHONPATH=src python - <<'PY'
import numpy as np, pandas as pd
from pesisresearch import scoring_runner as sr

y = [1] * 9 + [0] + [1] + [0] * 9
history = pd.DataFrame(dict(
    game_id=1, period=0, inning=0, turn=np.arange(20) // 10, appearance=1 + np.arange(20) % 10,
    origin=3, mask=4, year=2024, attempt_y=1.0, success_y=np.array(y, float),
    baseline_p=0.5, runner=[301] * 10 + [302] * 10, batter=900,
))
model = sr.fit(history, cutoff_year=2025)
print(sr.effects(model).round(6).to_string(index=False))
query = pd.DataFrame(dict(runner=pd.array([301, 302, None, 777], dtype="Int64"), origin=3))
base = np.array([0.5, 0.5, 0.5, 0.0])
print(sr.predict(model, query, base))
print(sr.predict(model, query, base, enabled=True).round(6))
lineup = np.full((1, 2, 12), np.nan)
lineup[0, 0, 2], lineup[0, 1, 11] = 301, 302
offsets = sr.owner_offsets(model, lineup)
owners = np.array([12, 12, 2])  # simulated third-alone state, runner from owner index 2
print(offsets[0, 0, owners[2]], offsets[0, 1, 11], offsets[0, 0, 12])
PY
```

Output:

```text
 field  entity_id  n  hits     delta       sd  prior_sd
runner        301 10     9  0.376145 0.307483      0.35
runner        302 10     1 -0.376145 0.307483      0.35
[0.5 0.5 0.5 0. ]
[0.592943 0.407057 0.5      0.      ]
0.3761448759301198 -0.3761448759301198 0.0
```

Local integration hook (maintainer side, not wired here): fit per fold with
`sr.fit(history, year)` on the adapter's lone-runner-on-third attempts with the parent's
chronological `baseline_p`, then `offsets = sr.owner_offsets(model, self.ids)` alongside
`joint_matches.table`. When the engine is in a third-alone state, add
`offsets[game, side, owners[2]]` once to the logit of the parent scoring probability; owner 12
and unknown runners add exactly zero, so the disabled path keeps the baseline bit for bit.
