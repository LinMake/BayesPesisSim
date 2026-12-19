# Recorded first-to-second opportunities

## What counts as an opportunity

Start with an announced, usable appearance with only first occupied and zero, one or two outs. Require exactly one point-success or point-failure tag for second and the actor to match the initial runner. Exclude pickoffs for all years because their treatment changed. Leave unrecorded intent unresolved. This excludes many opportunities with other runners. Restrict conclusions to this one situation.

The modern archive contains 44,639 usable first-only appearances. 41,239 pass these checks. Missing tags, multiple tags, identity conflicts and pickoffs can overlap. A shortcut declaring success when a run scores or second or third is occupied afterwards disagrees with 1,084 of the confirmed outcomes. With two outs a successful advance may disappear when the turn ends.

| Outs | Usable | Confirmed | Successful | Proxy disagreements |
|---|---:|---:|---:|---:|
| 0 | 20,252 | 18,658 | 63.50% | 141 |
| 1 | 12,802 | 11,901 | 56.63% | 160 |
| 2 | 11,585 | 10,680 | 47.54% | 783 |

There are also 97,809 earlier first-only appearances and 92,632 confirmed tagged outcomes, including 51,921 successes, in the selected historical cohort. The direct historical reader reproduced the separate event-audit labels and runner IDs for all 7,528 modern 2021 starts. The rich historical tags allow event-level development, subject to the selection caveats in [the archive audit](archive.md). These are observed credits and do not establish tactical intent. No other runner configurations are silently pooled in.

## Controlled simulation intervention

For each role, ability-grid value and out count, split the original distribution of (runs, next state) into confirmed successes, confirmed failures and other outcomes. Apply the same 120 pooled observations per role/state and the same ability tilt within this expanded table. Check that summing over the three categories reproduces the original CDF to numerical precision.

If c is the baseline probability of a confirmed tag and q is the proposed conditional success probability, the new destination CDF is

    F = (1 − c) F_other + c [(1 − q) F_failure + q F_success].

Leave c, the three within-label distributions, every other starting state, the batting policy, matchup effects and tie rules fixed. Use one uniform random draw to select a joint outcome. A frozen negative control must reproduce the archived roles forecast on the matched 1,000-trial seed. Monte Carlo paths can diverge after different sampled events. The original conditional diagnostic uses the lineup's posterior mean effect. The simulated original still includes random team effects. Replacing q removes that particular channel of individual variation, so the baseline comparison measures replacement, not a pure addition to player strength.

Predict all twelve slots and all out counts for both teams before each fixture. For event scoring, select the prediction by the observed state and slot. The simulator generates its own opportunities. Retrospective slot counts compare simulated exposures and expected tagged attempts and successes against actual slot totals. A substitute contributes to that slot. This does not independently validate an athlete's total production.

## Sequence declared before fitting the new event models

- H00 is the frozen control. Use full match diagnostics and 30 common unfiltered bankroll policies. Do not rank event models by the best realized strategy.
- E00 estimates the historical success rate. E01 conditions on outs. E02 is redundant inside a single base mask and is omitted. E03 adds role, E04 adds home/away and E05 adds the year-to-date deviation from preseason expectations at the observed case mix. Use the same exclusive weekly cutoff as the reference. The first run uses 2021+ observations.
- Use 2013–22 rolling event development with 2005+ history, subject to gaps. Do not use any 2023+ labels for hyperparameter choice. Report the missing 2015 fold. Choose the simplest model within one paired seasonal standard error of the lowest mean annual event loss. Recheck that selected structure with older observations added separately.
- T varies population half-life only. Compare equal weighting with 30, 60, 90, 180, 365, 730, 1095, 1825 and 3650 calendar days. Apply weights at calendar-date resolution and compare event loss in the same earlier development folds.
- Introduce individual evidence separately. Compare the raw batter rate (fall back to the population when no data), then Beta prior strengths 2, 5, 10, 20, 50, 100, 200 and 500. Discount successes and trials to the prediction date, including inactivity. Use a fixed population specification while changing individual weights. Player rates without context adjustment can be confounded by their mix of opportunities. A pooled logistic extension is the subsequent comparison.
- A later runner-specific intervention requires tracking the advancing runner inside the simulator. Do not pass historical runner identities as simulated inputs. No future lineup, outcome or betting result can choose a model for a historical fixture.

Report ECE with ten fixed bins, AUC, Brier and log loss, performance by season, exposure diagnostics and matched bankroll tests. Use paired differences by date. A probability gain on a narrow ability may have negligible impact on the overall match. No automatic promotion.
