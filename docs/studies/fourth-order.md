# Fourth-inning termination and OpenOrder on TrackRun2

**Use FourthOpen for the next structural investigation. Keep TrackRun2 as the frozen forecasting benchmark.** The corrected rules removed 97.2% of the excess fourth-inning halves. Adding OpenOrder brought the distribution of later regular openers closer to the replay. The combined arm improved log loss on three independent simulation streams, but the original screen went the other way and the uncertainty intervals include zero.

## Replay audit and structural results

The observed path explains 662 of 663 omitted fourth-inning replies. In 654 cases the responding team already led. In eight more the second period was tied and the responding team had won period one in a no-points series. The only unexplained omission was game 106563, where period two ended 11–1 and the replay also lacks a third-inning reply. No exception was fitted. No recorded fourth reply continued after taking the lead. The phase check includes all eight 2024 phase-3 games.

| Original stream | Fourth halves | Fourth appearances | All appearances | Regulation runs |
|---|---:|---:|---:|---:|
| Observed | 2929 | 24955 | 122296 | 11103 |
| TrackRun2 | 3592 | 32597 | 129718 | 11630 |
| Balanced | 3592 | 32598 | 129721 | 11631 |
| Omit | 2955 | 26647 | 123770 | 10991 |
| Chase | 2955 | 25924 | 123047 | 10886 |
| Fourth | 2947 | 25858 | 122981 | 10880 |
| FourthOpen | 2947 | 25796 | 122750 | 10900 |

Counts are rounded averages over replications. Omission removed most of the excess. Ending a started chase at the winning transition removed another 723 appearances and the clinching-tie rule removed 67 more. The latter preserved all match probabilities in the original run.

| Inning | Actual appearances | FourthOpen | Difference | Actual runs | FourthOpen |
|---|---:|---:|---:|---:|---:|
| 1 | 33643 | 31806 | −1837 | 2869 | 3037 |
| 2 | 32114 | 32642 | +528 | 2999 | 2861 |
| 3 | 31584 | 32505 | +921 | 2980 | 2877 |
| 4 | 24955 | 25796 | +841 | 2255 | 2125 |

**The total masks offsetting errors.** FourthOpen generated 454 excess appearances overall but too few in inning one, where it also scored too often. Fourth-inning opportunities remain too high even though the number of halves is close. Across the three repeats, FourthOpen produced 122,747–122,754 appearances and 10,899–10,902 runs.

Among identifiable later regular openers, TrackRun2 repeated the previous regular slot about 0.005% of the time. FourthOpen reached 9.12% versus 9.57% observed. The next numbered slot opened 41.70% versus 43.56% observed. FourthOpen produced 38,674 empty starts versus 38,148 observed. The empty-to-lone-first rate was 58.79% versus 60.12%. The number of lone-first starts moved from 30,748 to 29,204 against 29,560 observed.

## Original matched screen

| Arm | Log loss | Brier | AUC | Accuracy | 2025 EUR | 2026 EUR | Continuous EUR |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | .539439 | .182271 | .794154 | 73.44% | 1143.05 | 878.77 | 1004.48 |
| Balanced | .540083 | .182466 | .793669 | 73.56% | 1087.77 | 893.17 | 971.57 |
| Omit | .540145 | .182505 | .793540 | 73.56% | 1127.47 | 862.80 | 972.79 |
| Chase | .540213 | .182524 | .793499 | 73.56% | 1127.70 | 889.64 | 1003.24 |
| Fourth | .540213 | .182524 | .793499 | 73.56% | 1127.70 | 889.64 | 1003.24 |
| FourthOpen | .539890 | .182397 | .793689 | 73.67% | 1132.11 | 862.73 | 976.71 |

Balancing the opening side accounted for +0.000645 log loss on this stream. Omit added 0.000062 and Chase added 0.000068. FourthOpen recovered 0.000323 versus Fourth, still 0.000451 behind TrackRun2. All adjacent intervals include zero. These differences are small relative to simulation noise.

## Three independent repeats

| Averaged probabilities | 2023 log loss | 2024 | 2025 | 2026 | Overall | Brier | AUC | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | .507170 | .580084 | .535027 | .537683 | .540406 | .182641 | .793214 | 73.56% |
| OpenOrder | .506872 | .579400 | .535334 | .537578 | .540209 | .182592 | .793532 | 73.78% |
| Fourth | .507447 | .579760 | .534384 | .537547 | .540196 | .182543 | .793408 | 73.67% |
| FourthOpen | .506764 | .579589 | .534712 | .537596 | .540079 | .182492 | .793616 | 73.56% |

FourthOpen minus TrackRun2 log loss was −0.000423, −0.000431 and −0.000129 across the three repeats. Averaged probabilities improved all four seasons versus TrackRun2. The paired change was −0.000327 (95% interval −0.000760 to +0.000104). Classification accuracy was unchanged and binned calibration error rose from 0.0340 to 0.0355. Against Fourth the difference was −0.000117 (−0.000619 to +0.000358). Against OpenOrder it was −0.000130 (−0.000554 to +0.000315). Repeating simulation seeds does not create independent historical test games.

| Averaged probabilities | 2025 EUR | 2026 EUR | Continuous EUR | Bets | Max drawdown | Profitable settings / 30 |
|---|---:|---:|---:|---:|---:|---:|
| TrackRun2 | 1152.93 | 881.58 | 1016.40 | 109 | 40.6% | 2 |
| OpenOrder | 1130.42 | 932.86 | 1054.53 | 111 | 40.9% | 3 |
| Fourth | 1216.23 | 894.29 | 1087.66 | 112 | 40.5% | 3 |
| FourthOpen | 1180.79 | 928.52 | 1096.39 | 110 | 40.1% | 4 |

The independent FourthOpen balances were EUR 1,033.52, 1,053.18 and 1,031.03. Averaging forecasts changes which bets qualify. Excluding fixture 128899 and resettling the averaged forecasts gave EUR 1,110.58 versus 1,030.92 for TrackRun2. The original run lost money, every averaged model lost in 2026 and drawdowns were substantial. There is no reliable evidence of a stable edge.

**Next study.** Start with first-inning empty-base sequences, skips and joker usage. Compare runs per appearance and the distribution of outs by batting position before adjusting ability estimates. Test fourth-inning appearance length separately and preserve the frozen control.

## Experiment design

The [reach and rotation audit](reach-rotation.md) found that TrackRun2 generated all 14,368 possible regulation halves. The historical count was 13,704. This experiment ports the [previously studied stopping rules](stopping-method.md) to the tracked-runner simulator. Use the same rolling Miesten Superpesis folds (221, 231, 226 and 222 games), 10,000 draws per fixture per stream. The two special continuation games remain in the 900 match forecasts. Regulation checks exclude them, leaving 898 games and 1,796 periods.

Each step inherits its predecessor. Use only pregame phase and the evolving simulated score. No recorded toss, inning result or period result enters prediction.

| Step | Change |
|---|---|
| TrackRun2 | Reproduce the archived home-first control, full innings |
| Balanced | Alternate which team starts across draws, reverse it for period two |
| Omit | Skip a fourth-inning reply when the replying side already leads |
| Chase | Also end a started reply at the first transition that takes the lead |
| Fourth | Also allow a period tie to clinch the match when the replying team won period one in a no-points series |
| FourthOpen | Add only OpenOrder to Fourth |

OpenOrder learns the relative regular batting slot at the start of innings 2–4 from earlier seasons with shrinkage toward the original skip policy. It leaves joker choice and mid-inning skips intact. The separately archived OpenOrder comparator uses the original full-inning rules. Compare FourthOpen to Fourth to isolate the opening change. Comparing FourthOpen to archived OpenOrder tests the complete stopping and batting-side package together. The original rotation clock, player skills, sampled runner identities, extra innings and contest behavior are unchanged.

The score target counts every run in the final transition. Individual plays inside one recorded appearance cannot always be separated. Ending the reply after a decisive transition cannot overturn a decided ordinary period. It can change random numbers consumed by subsequent periods and tiebreaks. A paired seed is reset at every match replication. The balanced opening side is a pregame approximation. The historical phase-2 playoff interpretation also applies to the eight 2024 phase-3 games in the [relegation and qualification series](https://www.superpesis.fi/ajankohtaista/edessa-isojen-otteluiden-viikko). The original phase check stopped at these games. The new check accepts phase 3 only for 2024 and rejects unknown phases. No 2024 qualification game is dropped.

The model comparison uses whole-date paired bootstrap intervals for log loss and Brier. These condition on simulated forecasts, do not account for model selection and do not provide independent validation seasons. The three new streams use offsets of 40, 80 and 120 million with archived controls at identical offsets. Their average excludes the original run. Recompute metrics and stakes from the average probabilities once per game.

For the 442 priced matches, start each annual account at EUR 1,000 and separately carry one continuous account from 2025 through 2026. The reference policy uses quarter Kelly, a minimum 10% edge (probability times decimal price minus one), and a 5% cap per wager. Daily bets share the opening balance. Cross full, half and quarter Kelly with 0%, 5%, 10%, 15% and 20% edges and 5% or 10% caps. These 30 settings are correlated. The filtered policy removes the one above-100% payout and resettles later bets. No prices are changed.

## Reproduction

Use the [previous run's prerequisites](reach-rotation.md#files-and-commands), including RunnerSeedSim1–3, ReachOrderSim0–3, third-base tags and the validated odds file. Keep the same configured output root.

```powershell
python -m pesisresearch.fourth_order
python -m pesisresearch.fourth_order --replicate
python -m pesisresearch.fourth_order_report
python -m unittest discover -s tests
```

All 313 tests passed. The report checks annual control files byte for byte, regular-season playoff isolation, schedule and market alignment, annual scoring totals, seed offsets and balances. FourthOrderComparison contains the aggregate publication files. In the grid, blank cells mean a model was only evaluated in the original screen. The logged upstream event score stays fixed across these arms.

[Replay checks](fourth-order-results/history.csv) · [Structural distributions](fourth-order-results/structure.csv) · [Opener frequencies](fourth-order-results/openings.csv) · [Independent structural checks](fourth-order-results/repeat_structure.csv) · [Match scores](fourth-order-results/metrics.csv) · [Paired intervals](fourth-order-results/pairs.csv) · [Reference policy](fourth-order-results/policy.csv) · [Strategy grid](fourth-order-results/grid.csv)
