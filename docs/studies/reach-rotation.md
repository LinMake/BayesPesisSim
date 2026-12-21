# Reaching first and carrying the batting order between innings

**Keep TrackRun2 as the benchmark.** Learning which regular opens later innings repaired a large rotation error. It improved the distribution of opportunities across batting positions. The match forecast gain was small and changed sign across simulation streams. Runner1 still has the best log loss among the three independently repeated models.

## Where the extra first-base situations come from

Across 2023–26 the replay contained 38,148 empty-base appearances. The batter appeared on first in a linked snapshot 22,947 times. In 22,933 of those cases only first was occupied at the end of the appearance. Every empty-to-lone-first destination had corresponding batter evidence.

TrackRun2 generated 7.2% too many empty starts and underestimated the chance of creating a lone runner by 1.55 percentage points. Even with that lower rate, it created 1,008 excess lone-first destinations. A global increase in reach probability alone could worsen the excess count.

| Model | Regulation appearances | Empty starts | End alone on first | Rate | Next regular opens | Same regular reopens |
|---|---:|---:|---:|---:|---:|---:|
| Observed | 122296 | 38148 | 22933 | 60.12% | 43.56% | 9.57% |
| TrackRun2 | 129718 | 40877 | 23941 | 58.57% | 57.45% | 0.005% |
| ReachSlot | 129643 | 40785 | 23932 | 58.68% | 57.42% | 0.005% |
| ReachHalf | 129681 | 40864 | 23936 | 58.58% | 57.41% | 0.005% |
| OpenOrder | 129471 | 40632 | 23887 | 58.79% | 41.63% | 9.17% |
| OpenInning | 129466 | 40629 | 23887 | 58.79% | 41.47% | 9.39% |
| Combined | 129409 | 40559 | 23879 | 58.87% | 41.59% | 9.18% |

Counts are rounded averages over replications. The last two columns condition on an identifiable regular opener in later innings and a previous regular. Out of 9,120 such observed starts, 873 reopened with the same slot. The original model generated fewer than one on average. OpenOrder generated about 830. The sum of absolute errors across the 12 slots for later inning opening counts fell from 3,679 to 2,550 (31%). This includes joker openers. Total lone-first appearances, including cases with occupied bases before the preceding play, fell only from 30,748 to 30,680 versus 29,560 observed.

### Player ability and position

| Preseason ability | Observed empty starts | Observed rate | TrackRun2 | ReachSlot | ReachHalf |
|---|---:|---:|---:|---:|---:|
| Low | 6999 | 55.04% | 53.01% | 53.06% | 55.30% |
| Middle | 19835 | 58.57% | 57.83% | 57.97% | 58.02% |
| High | 11314 | 65.96% | 64.52% | 64.63% | 62.35% |

Halving the individual Reach adjustment helped the low group but widened the high group's error. TrackRun2 generated 8,241 low-group starts and only 10,430 high-group starts. This suggests checking which players receive the opportunities before changing individual ability scales.

| Batting slot | Observed rate | TrackRun2 | ReachSlot | OpenOrder |
|---|---:|---:|---:|---:|
| 1 | 63.62% | 63.00% | 62.77% | 63.01% |
| 2 | 62.69% | 62.21% | 62.68% | 62.18% |
| 3 | 57.53% | 60.62% | 61.79% | 60.59% |
| 4 | 55.73% | 56.46% | 57.25% | 56.48% |
| 5 | 60.06% | 56.17% | 57.28% | 56.18% |
| 6 | 56.51% | 55.74% | 55.13% | 55.72% |
| 7 | 51.84% | 49.80% | 49.49% | 50.21% |
| 8 | 53.35% | 50.55% | 49.89% | 51.41% |
| 9 | 53.94% | 49.84% | 52.18% | 51.18% |
| 10 | 58.16% | 57.85% | 55.93% | 57.84% |
| 11 | 64.12% | 60.48% | 62.77% | 60.47% |
| 12 | 59.90% | 58.80% | 57.64% | 58.81% |

The observed-exposure-weighted mean absolute slot rate error was 1.54 percentage points for TrackRun2, 1.57 for ReachSlot, 1.72 for ReachHalf and 1.47 for OpenOrder. OpenOrder moved the count of slot 2 appearances with a lone runner from 8,721 to 8,932 against 9,179 recorded. Slots 4 and 5 still received 4,211 combined against 3,381 recorded.

## Match accuracy and bankroll

The reference strategy uses EUR 1,000, quarter Kelly, a minimum 10% expected edge (probability times decimal price minus one), and a 5% cap per wager. Annual balances reset, while continuous balances carry forward across the same 442 markets in 2025–26. All bets on a day use the same opening balance.

| Original stream | Log loss | Brier | AUC | Accuracy | 2025 EUR | 2026 EUR | Continuous EUR | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | .539439 | .182271 | .794154 | 73.44% | 1143.05 | 878.77 | 1004.48 | 41.1% |
| ReachSlot | .540043 | .182545 | .793595 | 73.67% | 1113.98 | 862.16 | 960.43 | 42.4% |
| ReachHalf | .539977 | .182499 | .793798 | 73.44% | 1175.40 | 892.30 | 1048.80 | 39.6% |
| OpenOrder | .539681 | .182363 | .793790 | 73.56% | 1130.68 | 848.73 | 959.64 | 40.7% |
| OpenInning | .539579 | .182343 | .794028 | 73.67% | 1115.19 | 832.36 | 928.24 | 41.5% |
| Combined | .539918 | .182458 | .793651 | 73.67% | 1211.62 | 884.37 | 1071.52 | 40.6% |

All paired log-loss intervals included zero. ReachSlot cost 0.000604 versus TrackRun2. Halving Reach recovered 0.000066. OpenOrder cost 0.000242 versus TrackRun2 and OpenInning recovered 0.000102. Adding the slot term to OpenOrder cost 0.000237. Combined had the largest original-stream balance, but worse log loss and only three profitable settings out of 30. Excluding anomalous fixture 128899 and resettling gave EUR 1,018.66 for TrackRun2 and 1,084.78 for Combined. No price was changed.

### Three independent repeats

Repeat OpenOrder because it addresses the observed opening-order mismatch. Use the same independent streams as the runner study and average the three new probabilities per match before evaluating or placing bets. Runner1 is an archived comparator. No new arm combines it with OpenOrder.

| Averaged probabilities | Log loss | Brier | AUC | Accuracy | 2025 EUR | 2026 EUR | Continuous EUR |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | .540406 | .182641 | .793214 | 73.56% | 1152.93 | 881.58 | 1016.40 |
| Runner1 | .539647 | .182429 | .793782 | 73.56% | 1164.31 | 823.76 | 959.11 |
| OpenOrder | .540209 | .182592 | .793532 | 73.78% | 1130.42 | 932.86 | 1054.53 |

OpenOrder minus TrackRun2 log loss was +0.000068, −0.000575 and −0.000081 on the three individual streams. The averaged difference was −0.000198 (95% interval −0.000630 to +0.000245). OpenOrder improved 2023, 2024 and 2026 on averaged probabilities. Its individual balances were EUR 950.68, 1,013.81 and 928.19. Averaging probabilities changes which bets qualify. Only 3 of 30 averaged OpenOrder policies finished above EUR 1,000, compared with two for TrackRun2 and zero for Runner1. The grid crosses quarter, half and full Kelly with 0%, 5%, 10%, 15% and 20% edges and 5% or 10% caps. These correlated results do not establish profitability.

**Why opportunities remain high.** This frozen forecast branch plays all 14,368 regulation halves versus 13,704 observed. Of the 664 extra halves, 663 are in the fourth inning. At the observed mean of 8.924 appearances per half, the count difference accounts arithmetically for about 5,926 of TrackRun2's 7,422 excess appearances (80%). The remainder reflects 9.028 simulated appearances per half. This is a descriptive decomposition. Missing fourth halves may have different expected lengths. Next, retest the earlier fourth-inning termination logic on this branch while holding the opening policy fixed, then check regular skips and joker use.

## Design and reproduction

Use the [previous rolling setup](first-holds.md). The four folds have 221, 231, 226 and 222 games. New estimates use regulation history from 2021 until the end of the prior season. Use 10,000 simulated games per fixture per stream. The control is TrackRun2 throughout. The original seed and three independent seed ranges are paired across models. Repeating the simulation does not create new historical games.

**Target.** Start with empty bases and measure a destination with only first occupied, regardless of outs. This directly creates the situation in the earlier study. The [actor audit](reach-order-results/evidence.csv) checks whether the recorded batter appears on first in any linked snapshot. Moving beyond first can produce a different destination. We retain all recorded regulation appearances for descriptive counts including terminal states. The kernel offsets use usable history only. Two special continuation games (76284 and 76412) have no simulated regulation and are excluded from regulation evidence as in hitter.evidence. Both remain in match scoring. These definitions differ slightly from the earlier usable-state audit.

**ReachSlot.** For each batting slot and out count, estimate the historical empty-to-lone-first rate with 120 prior observations from the three-slot role. Multiply the acceptance weight of lone-first destinations by the slot versus role odds ratio. Renormalize by the maximum weight to preserve rejection sampling. Other starting states are unchanged.

**ReachHalf.** Retain ReachSlot and halve the log of the existing individual Reach acceptance weight on empty starts. This tests overlap with the general batter rating, which remains fully active. Strength bands use the preseason starter's posterior Reach log odds minus the slot background at zero outs and empty bases. The cut points are −0.10 and +0.10. Unseen players receive background rates. Substitutes are grouped with the starter's slot.

**OpenOrder.** Branch from TrackRun2. Replace only the empty-base skip distribution for a regular opening innings 2–4 of a period. Estimate the offset from the regular slot after the previous inning's last regular. Use only consecutive innings with an identifiable previous regular. A joker opening the inning still uses the frozen policy. Shrink the nine potential positions toward the original zero-out skip distribution with 20 pseudo-observations per cursor. Period starts, mid-inning skips, joker choice, inning termination and extra innings remain unchanged. The observed offset can reflect interrupted turns, skips or tactical choices. It does not identify their cause.

**OpenInning** adds inning-specific distributions shrunk toward OpenOrder with 60 pseudo-observations. **Combined** adds ReachSlot to OpenOrder. Compare it to both parents to isolate each change. These smoothing values were fixed for the screen. The reports use paired whole-date bootstrap intervals, conditional on simulated forecasts, without correction for repeated historical model selection. No model is promoted on bankroll alone.

### Files and commands

Use the [joint match prerequisites](joint-matches.md#reproduction), completed JointMatchSim and RunnerSeedSim1–3 snapshots and unchanged step 05b odds. Reuse completed archives. The seeds command is only needed if those runner snapshots are missing.

```powershell
python -m pesisresearch.runner_seeds
python -m pesisresearch.reach_rotation
python -m pesisresearch.reach_rotation --replicate
python -m pesisresearch.reach_order_report
python -m unittest discover -s tests
```

All 310 tests passed. The report checks all four annual control files byte for byte, reconciles historical starts and destinations, and matches dates, results and prices. The constant upstream event metric in the execution log is separate from the match results. Only aggregates are published.

[Frequency breakdown](reach-order-results/frequencies.csv) · [Structural errors](reach-order-results/errors.csv) · [Slot adjustments](reach-order-results/offsets.csv) · [Match scores](reach-order-results/metrics.csv) · [Paired intervals](reach-order-results/pairs.csv) · [Reference policy](reach-order-results/policy.csv) · [Full grid](reach-order-results/grid.csv) · [Repeat scores](reach-order-results/repeat_metrics.csv) · [Repeat intervals](reach-order-results/repeat_pairs.csv) · [Repeat grid](reach-order-results/repeat_grid.csv)
