# Fitted role probabilities for #42

Read-only adapter for fourth-inning replies in FourthOpen and CleanClock.
Fit once per season and model. This conditions on a supplied batter and
appearance. It does not simulate their selection, target censoring, subsequent
rotation exhaustion or an accepted draw.

## Private mapping

Use the same states.parquet cohort as event_study.run and the branch's original
first-only tags from rates.sources. Before calling fit, verify unique game,
period, inning, turn and appearance keys and join labels one-to-one on those
keys. Preserve the full state training population across innings and outs.
Do not filter to the fourth replies used for held-out queries. Required fields follow.

* year, usable (boolean), s (0–23), runs (0–4), t (0–24), slot (1–12), end.
  Optional mask and outs must agree with s. Use the same state encoding as
  transitions.prepare. Preserve winning-turn usability and original end codes.
* label on first-only states 1, 9 and 17 is 0 for confirmed failure, 1 for
  confirmed success, 2 for recorded other. A missing join cannot become 2.
  Missing labels or a missing confirmed class at any out count disable the
  credit fit. All 24 origins are needed to reproduce the production tilt.
  Invalid or singular expectancy systems must be investigated upstream.

~~~python
from pesisresearch.role_kernel_trace import fit, trace, ability_index

fitted = fit(history, year=2026, model="CleanClock")
bins, report = trace(fitted, year=2026, s=17, slot=slot, appearance=appearance,
                     j=ability_index(side_shift, theta[slot - 1]),
                     q=first_probability, skill=skill_vector, delta=runner_shift)
~~~

The returned bins have one row per item = 25 × runs + t. Report has one
row per stage. Keep private context inputs and linked rows local.

## Reconstructing the exact context

* Fit excludes current and future seasons before counting transitions.
  FourthOpen uses earlier usable rows (rule 2). CleanClock also removes
  only terminal rotation_candidate transitions (rule 6, repeated-pair
  clock). See runner_seeds.replicate, order_clock.OrderClock.rule_options,
  fourth_order.options and event_study.run. Rule metadata does not reproduce
  the half clock. Use actual archived appearances to define the query panel.
* Supply j from conditional.turn or reconstruct from the realized side shift
  and regulation slot effect via ability_index. A posterior mean cannot
  reconstruct a particular draw. The production role kernels use slots
  1–3, 4–6, 7–9 and 10–12. Report slot_group separately splits 1, 2–6,
  7–9 and jokers. Preserve phase 5–8, other phases and year. Do not mix
  roles before computing probabilities.
* For 17 use the exact first-only HB3 probability at two outs from
  second.first_forecast and event_study.run (probs[slot-1, 2] on that side).
  A negative q explicitly requests the production base fallback. Missing q
  leaves the conditioned stage unavailable. Loaded state 23 takes the
  unchanged ability proposal regardless of q. The target-base-3 intervention
  is for third alone. These arms use the padded 40-wide matchup path,
  without the alternate hold, pickoff or attempt interventions.
* Optional analytic accepted_law needs the 125 skill factors for that
  batter and state from hitter.factors and, for 17, the actual runner shift
  from matchup[0, slot-1, owners[0]] including the explicit unknown-owner
  index when used by the engine. Supply zero only for a known zero effect.
  For 23 the runner factor is one. conditional.turn retries the same proposal
  on this path. Its fourth-inning out factor is one, with no late or pressure
  override. Multiplication by skill and advance_accept followed by normalization
  gives the accepted distribution. No realized items are produced.
* The #42 appearance and fixture schemas alone lack training counts, labels,
  j, q, per-item skill and runner effects. Check the original frozen fit and
  draw inputs. Leave unavailable stages blank. Do not infer probabilities
  from accepted items, reconstruct owners from masks or use held-out outcomes.

## Interpretation and synthetic checks

The empirical role frequencies use actual support. A zero role count gives
a missing empirical stage and a population-only pooled stage if available.
Role pooling adds 120 common pseudo-counts. The ability tilt uses production
expectancy and grid. The independent label mixture checks all 125 cumulative
bins against conditional.credit_tables, including the unconfirmed component.
The ability CDF is checked against batting_roles.kernels. Absolute tolerance
is 1e-12. Unsupported upstream stages are diagnostic only. No fallback is
silently substituted for a failed production fit.

For 17 the denominator is live mass at exactly zero runs. For 23 it is live
mass at exactly one run. Terminal 24 is excluded. Empty mass uses item 16
or 41 respectively. A zero denominator leaves the ratio blank. For pooled
queries sum weighted empty masses and divide by summed weighted live masses
on identical supported contexts. Inspect coverage before comparing with
actual continuations. Winning stops and exhaustion can censor live items.

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p test_role_kernel_trace.py
PYTHONPATH=src python -m unittest discover -s tests -p 'test_empty_base*.py'
PYTHONPATH=src:tests python - <<'PY'
from test_role_kernel_trace import training
from pesisresearch.role_kernel_trace import fit, trace
for name in ("CleanClock", "FourthOpen"):
    fitted = fit(training(), 2023, name)
    for s in (17, 23):
        _, report = trace(fitted, year=2023, s=s, slot=2, appearance=6, j=130, q=.7)
        print(name, s, report[["stage", "status", "empty_given_live", "cdf_error"]])
PY
~~~

Synthetic slot 2 at grid center gives 0 → .659341 → .659341 → .403559
for CleanClock 17 and 0 → .657534 → .657534 → .329199 for FourthOpen 17.
Loaded one-run ratios stay .5 at all four stages. Acceptance inputs were
omitted in this example. Historical validation is pending.
