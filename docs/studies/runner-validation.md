# Historical runner validation

All ten runner branches were tested together against the 2021–26 Miesten Superpesis replay. See the [runbook](../runner-runbook.md) for reproduction. These are exploratory results on repeatedly inspected seasons. The default predictor remains unchanged.

## Reconstruction

The integrated reader selects the required state fields explicitly. The private states table has its own end flag, which previously collided with the final replay position. Both movement and outcome extraction now call the same trailing-skip detector. The batch outcome resolver processes one ordered play stream. With normalization disabled all 41 original fields matched the previous export across 216,429 runner records.

| Audit | Before skip normalization | After |
|---|---:|---:|
| Accepted regulation appearances | 176,151 | 183,688 |
| Multiple-batter exclusions | 7,681 | 134 |
| Accepted kunnari markers of 1,452 | 1,377 | 1,379 |
| Eligible isolated runner outcomes | 43,953 | 46,784 |

Of 7,547 groups ending in verified neutral skips, 7,537 passed every remaining check. Eight still had conflicting actors and two lacked actors. Skips remain in the replay for tactical studies. All 183,688 accepted rows passed the independent legality audit. The 651 exclusions include censored appearances, unmatched actors, 134 uncertain batter changes, five technical outs, two other out-count conflicts and one contradicted marker. No manual overrides were used.

The 2,831 recovered training examples contain 21 successes and 2,810 failures. The previous eligibility rule disproportionately removed failures. All previously eligible rows remained. The model still estimates success conditional on classified resolutions and excludes holds and unresolved events.

[Annual exclusions](runner-results/movement-reasons.csv) · [Skip recoveries](runner-results/movement-skip_recoveries.csv)

## Identity propagation

Using observed transitions and feeding the estimated identities forward, seed 42 on 2023–26 produced the following counts. These include traceable destinations in multi-runner situations.

| Destination | Eligible | Correct with conservative tracking | Correct with sampling | Wrong with sampling |
|---|---:|---:|---:|---:|
| First | 69,154 | 49,949 | 64,199 | 4,841 |
| Second | 43,278 | 16,355 | 37,373 | 5,629 |
| Third | 29,603 | 4,202 | 23,603 | 5,542 |
| Total | 142,035 | 70,506 | 125,175 | 16,012 |

Sampling left 848 identities unknown. Compared to the preceding skip-excluding export it gained 135 traceable destinations. Across seeds 42–44 and 141,900 common destinations per seed there were 14 correct-to-wrong and five wrong-to-correct changes. These are repeated draws on the same fixtures. Recovery improved representation but did not demonstrate better identification on the shared set.

[Chain scores](runner-results/chains.csv) · [Eligibility changes](runner-results/flows.csv) · [Matched draws](runner-results/seeds.csv) · [First divergence](runner-results/causes.csv)

## Individual event models

All 60 annual fits converged. Full joint log loss on the corrected 2023–26 evaluation rows fell relative to fitting with the old exclusions. Both training alternatives below were evaluated on the same corrected cases, using only earlier seasons to fit each fold.

| Starting base | Cases | Old training | Corrected training | Separate marginal estimates |
|---|---:|---:|---:|---:|
| First | 28,194 | 0.680828 | 0.662814 | 0.665855 |
| Second | 2,025 | 0.628094 | 0.624991 | 0.628275 |
| Third | 1,218 | 0.665349 | 0.664810 | 0.673394 |

Context-only forecasts initialized with 2021 data provide the inputs for the separate runner-memory experiment. The 2022 season initializes the runner evidence. On 31,437 opportunities, daily updating improved log loss over frozen preseason evidence by 0.000612 (date-bootstrap 95% interval for the difference −0.001059 to −0.000135). The 90-day half-life yielded the lowest pooled score, but its interval relative to daily updating included zero. These results concern individual events. Neither the joint estimator nor the memory model enters the tracking-only match study.

[Event metrics](runner-results/events.csv) · [Training and evaluation eligibility](runner-results/eligibility.csv) · [Temporal scores](runner-results/memory-scores.csv) · [Paired differences](runner-results/memory-paired.csv)

## Match-level validation and bankroll

The eight matched arms used 10,000 simulations per fixture on 900 matches across 2023–26.
Reach and the three original runner controls reproduced the archived annual CSVs byte for byte.
Track (identity tracking with zero effects) also reproduced Reach in every year.
In that placebo, the identity was known in 99.82%, 98.13% and 97.01% of simulated
lone-runner situations on bases one, two and three respectively. These are coverage rates.
Actual identity correctness requires historical replay.

| Model | Log loss | Brier | AUC | Correct | Final EUR |
|---|---:|---:|---:|---:|---:|
| Reach / Track | .540068 | .182552 | .793153 | 73.67% | 980.30 |
| Run1 | .539664 | .182391 | .793795 | 73.44% | 937.76 |
| Run2 | .539671 | .182397 | .793782 | 73.44% | 957.04 |
| Run3 | .539678 | .182399 | .793747 | 73.44% | 956.70 |
| TrackRun1 | .539453 | .182274 | .794141 | 73.67% | 981.39 |
| TrackRun2 | .539439 | .182271 | .794154 | 73.44% | 1004.48 |
| TrackRun3 | .539694 | .182386 | .793765 | 73.67% | 1016.08 |

TrackRun2 applies existing runner effects on first and second with sampled identities.
Its log-loss difference against Run2 was -0.000232 (95% date-bootstrap interval
-0.000668 to +0.000211). All three paired intervals included zero. These estimates
condition on one simulation seed. Independent match repetitions and prospective validation
remain outstanding. Keep the existing benchmark.

The bankroll uses saved forecasts matched to 442 private prices in 2025–26, EUR 1,000
carried across seasons, quarter Kelly, a 10% minimum expected edge and 5% cap.
The isolated checkout had no odds, so settlement was run separately on the same forecasts
using the original local odds file. TrackRun2 ended at EUR 1,143.05 and 878.77 when
each season started fresh. The odds for fixture 128899 imply payout above 100%.
Excluding it and resettling the full sequence gave EUR 1,018.66 for TrackRun2.
No price was edited. This does not establish a profitable strategy.

[Match scores](runner-results/matches.csv) · [Paired intervals](runner-results/match-pairs.csv) · [Coverage](runner-results/sim-coverage.csv) · [Bankroll grid](runner-results/bankroll.csv)

The integrated suite ran 297 unit tests with two data-dependent skips, and passed all 90 offline checks.
