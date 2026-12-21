# First-inning sequences, regular skips and joker usage on FourthOpen

**Keep FourthOpen for structural research and TrackRun2 as the frozen forecast benchmark.** None of the five changes established a reliable forecasting gain over FourthOpen. Next measure how often the simulator arrives at turn seven with each joker still unused. Separate availability from willingness to call a joker. Independently audit scoring and base advancement on turns 3–6 before further lowering out probabilities.

## Forecast results

The table uses the mean probabilities from the three independent repeats. Each row covers the same 900 matches. Lower log loss, Brier and calibration error (ECE) are better. Higher AUC and accuracy are better.

| Model | Log loss | Brier | AUC | ECE | Accuracy |
|---|---:|---:|---:|---:|---:|
| FourthOpen | .540079 | .182492 | .793616 | .035451 | 73.56% |
| FirstThree | .540142 | .182517 | .793408 | .034752 | 73.78% |
| FirstAll | .540082 | .182484 | .793502 | .040186 | 73.78% |
| Skip | .540175 | .182528 | .793489 | .034960 | 73.56% |
| Call | .539983 | .182460 | .793669 | .036070 | 73.67% |
| Choice | .540289 | .182565 | .793411 | .037966 | 73.78% |

Call improved log loss by .000096, with a paired difference interval of −.000548 to +.000341. It improved three of four years on averaged probabilities but only one of three independent streams over the whole panel. Choice ranked first on stream 0 and lost to FourthOpen on all three repeats. Every paired interval for log loss and Brier included zero. Extending FirstThree to FirstAll recovered .000060 log loss and left it effectively level with FourthOpen.

## Bankroll results

Quarter Kelly, 10% minimum edge, 5% cap, averaged probabilities. Annual columns reset to EUR 1,000. The continuous account carries the balance across years. Drawdown uses the continuous balance.

| Model | 2025 EUR | 2026 EUR | Continuous EUR | Bets | Max drawdown | Profitable policies out of 30 |
|---|---:|---:|---:|---:|---:|---:|
| FourthOpen | 1,181 | 929 | 1,096 | 110 | 40.1% | 4 |
| FirstThree | 1,135 | 829 | 941 | 112 | 42.1% | 2 |
| FirstAll | 1,163 | 836 | 972 | 113 | 41.6% | 2 |
| Skip | 1,198 | 896 | 1,074 | 110 | 41.5% | 4 |
| Call | 1,108 | 906 | 1,004 | 110 | 42.5% | 3 |
| Choice | 1,207 | 877 | 1,059 | 112 | 40.5% | 3 |

Every reference account lost money in 2026. Removing the one market with payout above 100% raised FourthOpen's continuous balance to EUR 1,111 and Call's to EUR 1,017. The original FourthOpen run finished at EUR 977 versus EUR 1,031–1,053 on the independent streams. Averaging forecasts changes threshold crossings and stakes, so the resulting balance can lie outside this range. The historical gains are fragile.

All 316 tests passed. The previous report reproduced all eight published tables byte for byte. The new report checked control forecasts, innings, seed offsets, prices and ledger balances.

[Replay checks](inning-results/history.csv) · [Structure](inning-results/structure.csv) · [Openers](inning-results/openings.csv) · [Sequences](inning-results/sequence.csv) · [First-inning slots](inning-results/first_slots.csv) · [Innings](inning-results/innings.csv) · [By year](inning-results/yearly.csv) · [Repeated innings](inning-results/repeat_innings.csv) · [Forecasts](inning-results/metrics.csv) · [Paired intervals](inning-results/pairs.csv) · [Reference balances](inning-results/policy.csv) · [All policies](inning-results/grid.csv)

In the sequence files, bands 0–4 denote turns 1, 2, 3, 4–6 and 7+. Inning and slot labels start at one. Blank rates have no eligible observations. Recorded outs are available only in the replay.

## Where the opening sequence diverges

Across 3,592 first-inning halves in the original stream, regular slots 1, 2 and 3 took their corresponding turns 3,487, 2,799 and 2,141 times in FourthOpen versus 3,446, 2,877 and 2,305 observed. These are marginal counts by position, not counts of an uninterrupted 1–2–3 sequence.

| Appearance | First out if still at zero, observed / FourthOpen / FirstThree | Encoded outs per turn, observed / FourthOpen / FirstAll | Runs, observed / FourthOpen |
|---|---|---|---|
| 1 | 7.13 / 10.20 / 7.64% | .071 / .102 / .077 | 24 / 24 |
| 2 | 30.01 / 27.98 / 26.82% | .289 / .268 / .259 | 47 / 46 |
| 3 | 33.79 / 33.39 / 33.61% | .292 / .323 / .311 | 91 / 157 |
| 4–6 | 44.41 / 43.04 / 43.22% | .334 / .402 / .377 | 1,351 / 1,437 |
| 7+ | 42.70 / 37.77 / 37.76% | .398 / .387 / .394 | 1,356 / 1,373 |

The largest excess in out accumulation occurs on turns 4–6. Recorded and encoded outs agree through turn six. For 7+, 4,752 outs were recorded against 4,894 encoded, so the recorded rate was .387. The first-out counts agree throughout. The adjustment helped the opener but made the second turn worse. Turn three already scores about 66 excess runs even though the conditional first-out rate is close.

| Original stream | First-inning appearances | First-inning runs | Regulation appearances | Regulation runs |
|---|---:|---:|---:|---:|
| Observed | 33,643 | 2,869 | 122,296 | 11,103 |
| FourthOpen | 31,806 | 3,037 | 122,750 | 10,900 |
| FirstThree | 32,082 | 3,124 | 123,014 | 10,988 |
| FirstAll | 32,686 | 3,247 | 123,564 | 11,118 |
| Skip | 31,718 | 3,028 | 122,758 | 10,911 |
| Call | 31,878 | 3,041 | 122,753 | 10,908 |
| Choice | 31,806 | 3,037 | 122,747 | 10,899 |

FirstAll almost matched aggregate scoring through offsetting errors. It overpredicted the first inning by 378 runs and underpredicted the other innings combined by about 363.

## Tactical decisions

| Inning | Inferred regular jumps, observed / FourthOpen / Skip | Joker appearances, observed / FourthOpen / Call |
|---|---|---|
| 1 | 20.19 / 19.05 / 19.69% | 23.39 / 21.12 / 20.42% |
| 2 | 25.30 / 28.98 / 27.95% | 25.10 / 21.30 / 21.52% |
| 3 | 28.90 / 27.68 / 27.20% | 24.85 / 21.44 / 21.78% |
| 4 | 35.54 / 28.05 / 31.02% | 24.24 / 21.50 / 21.60% |

Skip moved three innings closer, with the largest change in the fourth. Choice shifted the share of any individual joker slot by less than 0.3 percentage points in each inning. Slot 10 still accounted for only 32.73% of first-inning joker appearances versus 33.77% observed.

The first-inning joker gap changes direction within the half. FourthOpen opened with a joker 2.76% of the time versus 4.04% observed. It then used jokers too often on turns two and three (19.24% and 19.14% versus 15.81% and 15.53%). From turn seven onward it used them only 23.96% of the time versus 32.00%. Call reduced early overuse, but late use barely changed at 23.97%. This suggests checking remaining joker availability and conditional call probabilities by appearance before fitting another inning multiplier.

## Experimental design

The [previous study](fourth-order.md) found too few first-inning appearances despite excess first-inning scoring. This experiment keeps FourthOpen's phase rules, regular openers, runner tracking and player abilities. A first inning here means inning one of either regulation period. The sequence restarts each half and counts jokers as appearances. Extra innings do not use the interventions.

Fit the new tables on reconstructed 2021-onward regulation appearances strictly before each target season. Use the same rolling forecasts for 2023–26 as before. The simulator receives its own current state, cursor and used joker mask. Observed decisions in the target year are for diagnostics only. A 900-match forecast panel includes two continuation games excluded from the 898-match structural panel.

| Variant | Parent | Only change |
|---|---|---|
| FirstThree | FourthOpen | Adjust out odds separately on first-inning appearances 1, 2 and 3. |
| FirstAll | FirstThree | Extend adjustment to appearances 4–6 and 7+, separately. |
| Skip | FourthOpen | Estimate empty-base regular offsets within a half by inning, outs and expected next slot. |
| Call | FourthOpen | Change joker call odds by inning, holding conditional joker selection fixed. |
| Choice | FourthOpen | Change the joker slot mix by inning at fixed call probability. |

For the first two arms, compare the probability of increasing the encoded out count to the pooled probability for the same base/out state and role (slots 1–3, 4–6, 7–9 or jokers). Use usable transitions, half a count per pooled outcome and 80 pooled pseudo-observations per cell. Reweight the complete transition by the ratio of these probabilities for its outcome, normalized for rejection sampling. This retains the conditional distribution of runs and bases within each outcome, so a change in outs can still change scoring. The terminal code represents three outs even for some other endings. Compare the encoded totals with recorded outs in the observed rows. Actual outs on those simulated endings are unidentifiable.

Count a possible skip only after a regular has batted in that half, when another regular bats on empty bases. The expected position follows the last regular, even across jokers. A different position is an inferred jump. Substitutions, interrupted turns and recording problems can resemble tactical decisions. Retain the old distribution with weight 30 and keep the original opener policy.

For joker fits, require a known cursor and a valid unused option. Compare each inning with pooled experience in the same state, used mask and cursor. Shrink calls toward pooled odds via 40 prior observations on probability and slot proportions via 20 prior calls, with half-count smoothing. Apply relative odds or share multipliers to the existing player model. Zero-probability slots stay unavailable. Report all joker appearances per appearance and slot mix among jokers. These marginal rates also depend on how often the simulator reaches each situation.

## Reproduction

Use the same local inputs as the preceding study, including the completed FourthOrderSim0 through FourthOrderSim3 archives and RunnerMovements. With the project environment and output directory configured, run

```powershell
python -m pesisresearch.inning_policy
python -m pesisresearch.inning_policy --replicate
python -m pesisresearch.inning_report
python -m unittest discover -s tests
```

Stream 0 uses 10,000 simulations per fixture and checks the four annual FourthOpen files byte for byte. Repeat each challenger at offsets of 40, 80 and 120 million with archived FourthOpen at matching offsets. Average these three independent probabilities per game before scoring or betting. The average excludes stream 0. The logged upstream event score stays fixed because these interventions change the match simulation. Resample whole dates for paired intervals. The intervals condition on the forecasts and omit model selection uncertainty. The same historical outcomes are reused across streams.

Use 442 priced matches and EUR 1,000 per year or one continuous account from 2025 through 2026. Cross full, half and quarter Kelly with minimum expected edges of 0%, 5%, 10%, 15% and 20% and per-bet caps of 5% and 10%. Edge is probability times decimal odds minus one. Same-day stakes use the opening balance. Keep the original prices and show the reference policy without markets paying over 100% as a sensitivity check. These are historical simulations.
