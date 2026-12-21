# First-base runner replication and recorded attempts

**Keep TrackRun2 as the benchmark.** Runner1 is the strongest candidate for prospective testing. It improved log loss on every independent simulation stream. The apparent benefit of batter identity for attempt frequency disappeared on replication. None of the four repeated models showed a dependable betting edge.

## Three independent repeats

The following scores use the mean match probability from the three new streams. Lower log loss, Brier and expected calibration error (ECE) are better. The fixed bankroll policy uses EUR 1,000, quarter Kelly, a minimum 10% edge and a 5% cap.

| Model | Log loss | Brier | AUC | Accuracy | ECE | 2025 EUR | 2026 EUR | Continuous EUR | Max drawdown | Profitable / 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | 0.540406 | 0.182641 | 0.79321 | 73.56% | 0.0340 | 1152.93 | 881.58 | 1016.40 | 40.6% | 2 |
| Runner1 | 0.539647 | 0.182429 | 0.79378 | 73.56% | 0.0396 | 1164.31 | 823.76 | 959.11 | 43.4% | 0 |
| TryContext | 0.539764 | 0.182446 | 0.79366 | 73.67% | 0.0389 | 1174.68 | 846.07 | 993.86 | 43.6% | 1 |
| TryBatter | 0.539773 | 0.182463 | 0.79350 | 73.67% | 0.0397 | 1060.49 | 862.87 | 915.07 | 43.6% | 0 |

Runner1 improved log loss versus TrackRun2 by 0.001028, 0.000403 and 0.000840 separately. Averaging the three forecasts gave a paired difference of −0.000759 (95% interval −0.001648 to +0.000109). The gain persisted across seeds but sampling uncertainty across games remains. Calibration error increased. The continuous balance fell by EUR 57.30 relative to the control.

| New runs averaged, log loss | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|
| TrackRun2 | .507170 | .580084 | .535027 | .537683 |
| Runner1 | .506606 | .578942 | .534460 | .536933 |
| TryContext | .506976 | .578960 | .534628 | .536846 |
| TryBatter | .507102 | .578629 | .534627 | .537106 |

### Original stepwise comparison

| Model | Log loss | Brier | AUC | Accuracy | ECE | 2025 EUR | 2026 EUR | Continuous EUR | Max drawdown | Profitable / 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | 0.539439 | 0.182271 | 0.79415 | 73.44% | 0.0317 | 1143.05 | 878.77 | 1004.48 | 41.1% | 3 |
| Runner1 | 0.538940 | 0.182122 | 0.79448 | 73.44% | 0.0358 | 1112.23 | 843.71 | 938.39 | 42.9% | 0 |
| SuccessOnly | 0.539321 | 0.182259 | 0.79434 | 73.56% | 0.0371 | 1198.99 | 813.95 | 975.92 | 42.4% | 1 |
| TryContext | 0.539121 | 0.182176 | 0.79435 | 73.78% | 0.0427 | 1199.99 | 835.93 | 1003.11 | 43.9% | 2 |
| TryBatter | 0.538497 | 0.181977 | 0.79473 | 73.89% | 0.0409 | 1154.41 | 841.41 | 971.34 | 44.3% | 3 |
| TryRunner | 0.539013 | 0.182171 | 0.79447 | 73.67% | 0.0412 | 1094.19 | 822.14 | 899.58 | 45.0% | 0 |
| TryPitcher | 0.539064 | 0.182180 | 0.79435 | 73.67% | 0.0368 | 1144.19 | 833.82 | 954.04 | 43.5% | 1 |
| JointSuccess | 0.540596 | 0.182687 | 0.79299 | 73.33% | 0.0285 | 1073.59 | 798.23 | 856.98 | 49.2% | 1 |

Moving the runner adjustment to conditional success cost 0.000381 log loss. The context model recovered 0.000200. Adding the batter improved all four years on stream 0 with a paired change of −0.000624 (−0.001143 to −0.000101). Adding runner then pitcher to attempt frequency gave back 0.000516 and 0.000051. Replacing the complete success forecast cost another 0.001532. Only the original batter step excluded zero in the adjacent log-loss intervals, before accounting for multiple comparisons.

On streams 1–3, the batter step changed log loss by +0.000094, −0.000342 and +0.000275. The difference on the new averaged probabilities was +0.000010 (−0.000318 to +0.000358). This is why the initial improvement alone is insufficient to adopt TryBatter.

### All four streams averaged, including selection

| Model | Log loss | Brier | AUC | Accuracy | ECE | 2025 EUR | 2026 EUR | Continuous EUR | Max drawdown | Profitable / 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | 0.540152 | 0.182544 | 0.79356 | 73.56% | 0.0340 | 1181.11 | 837.33 | 988.98 | 40.6% | 2 |
| Runner1 | 0.539458 | 0.182348 | 0.79403 | 73.56% | 0.0371 | 1101.22 | 826.95 | 910.65 | 44.2% | 0 |
| TryContext | 0.539592 | 0.182375 | 0.79379 | 73.67% | 0.0427 | 1180.69 | 842.28 | 994.48 | 43.6% | 1 |
| TryBatter | 0.539442 | 0.182338 | 0.79375 | 73.67% | 0.0395 | 1068.84 | 850.30 | 908.84 | 44.3% | 0 |

The pooled TryBatter lead over Runner1 was just 0.000015 in log loss. The pooled paired interval ranged from −0.000581 to +0.000546. With the original included, the two models finished within EUR 2 of each other and both lost money.

The fixed policy changed its betting decision across four streams in 21 of 442 markets for Runner1 and 11 for TrackRun2. The mean within-match standard deviation of predicted home probability was about 0.38 percentage points for both. Small changes near a threshold matter. TrackRun2 ranged from EUR 894.38 to 1,071.56 and Runner1 from EUR 928.23 to 1,045.77. Excluding the anomalous price from the new averaged forecasts gave EUR 1,030.92 for TrackRun2 and EUR 973.66 for Runner1. No prices were edited.

### Conditional event checks

Of 43,875 regulation opportunities, 40,540 were confirmed. The other group included 2,685 missing tags and 570 pickoffs. Match outcomes and recorded attempts answer different questions. The following log losses pool the event diagnostics by held-out sample count. Each row adds one coefficient group to the preceding fit.

| Predictors | Recorded attempt | Success given recorded attempt |
|---|---:|---:|
| Outs and slot | .274788 | .662644 |
| Add batter | .274654 | .660866 |
| Add runner | .274573 | .660366 |
| Add pitcher | .274363 | .660324 |

The small event gains did not translate reliably into better match outcomes. Before expanding beyond first base, distinguish verified holds from missing evidence and pickoffs, then check whether the final simulated rate after all acceptance steps matches observed rates by outs and batting slot. Keep fresh games for prospective evaluation.

## Design

The [earlier study](joint-matches.md) selected Runner1 on these seasons. Keep TrackRun2 as the benchmark. The four rolling folds contain 221, 231, 226 and 222 games respectively, 900 distinct matches. Each model gets 10,000 simulated games per fixture per stream. Streams 0–3 use disjoint regulation match seed ranges starting at 100, 140, 180 and 220 million. Within a stream, each successive year gets a block of ten million seeds. Pair variants within each block. Keep the original upstream fitted models, year key, draws and pregame information fixed. The replications test match simulation noise only.

Stream 0 is the archived selection run. The new comparison averages probabilities across streams 1–3. Pooled averages all four including the original. Each average predicts the same 900 games once. All bankrolls are settled again from their own probabilities. No independent stream doubles the historical sample. Paired 95% intervals resample dates together and condition on the simulated forecasts. Model selection and uncertainty in fitting are outside these intervals.

### First-base mechanism

The full sequence uses stream 0. After reviewing it, we repeated TryContext and TryBatter on streams 1–3 alongside the runner comparison. Only a lone runner on first during regulation receives the intervention. Other bases, runner identity sampling, Reach, original batter strength, joker choices and extra innings remain as before. Each step inherits the previous one.

| Step | Change |
|---|---|
| Runner1 | Reproduce the archived runner adjustment on whole transitions |
| SuccessOnly | Apply the same runner log-odds effect to HB3 conditional success instead, removing the whole-transition adjustment on first |
| TryContext | Replace the kernel's recorded-attempt probability with an outs × batting slot estimate |
| TryBatter | Add batter identity to the attempt fit |
| TryRunner | Add the sampled runner's identity to the attempt fit |
| TryPitcher | Add the opposing pitcher to the attempt fit |
| JointSuccess | Keep TryPitcher and replace HB3 plus the runner adjustment as a unit with a jointly fitted conditional success model |

Use the same credit definition as the existing first-base transition tables. A recorded attempt requires exactly one matching point tag for the runner and no pickoff. The other class includes missing tags, multiple tags, pickoffs and actor mismatches, which can overlap. It cannot identify tactical intent. No unconfirmed event becomes a failed attempt. There were 44,639 usable lone-first starts including extra innings. The 43,875 regulation starts from 2021–26 supply the new fits and diagnostic evaluations. The inherited transition kernel retains its existing history.

Each year, fit separate logistic posterior modes on earlier seasons only. Use zero-centered normal priors with standard deviations 5 for the intercept, 1 for the outs-by-slot term, 0.25 for batter, 0.35 for runner and 0.20 for pitcher. Refit all included coefficients when adding a term. Unknown effects contribute zero. The success fit uses confirmed events only. The last swap also changes training history and removes the old explicit team component, so it cannot isolate any one coefficient.

For recorded-attempt probability a and conditional success q, mix the empirical joint distributions for other, failure and success with weights 1−a, a(1−q) and aq. Invert this mixed cumulative distribution with one uniform draw, keeping runs and occupied bases together. A rejection retries the same proposal. The existing batter skill acceptance step can still change realized frequencies. The event diagnostic uses actual actors in observed situations to check conditional predictions. Match simulations use pregame lineups and simulated runners only.

### Bankroll and files

Use the same 442 markets, EUR 1,000 initial balance, simultaneous daily stakes and a fixed quarter-Kelly policy with 10% minimum expected edge and 5% maximum per wager. Annual accounts reset. Continuous accounts carry forward. Edge equals probability times decimal price minus one. The full grid crosses 0%, 5%, 10%, 15% and 20% edges with 5% and 10% caps and quarter, half and full Kelly. Only the fixed policy is also resettled excluding payout above 100% (fixture 128899). Grid blanks denote interventions only run on stream 0.

[Match scores](first-attempt-results/metrics.csv) · [Paired intervals](first-attempt-results/pairs.csv) · [Fixed policy](first-attempt-results/policy.csv) · [All strategies](first-attempt-results/grid.csv) · [Seed sensitivity](first-attempt-results/stability.csv) · [Conditional scores](first-attempt-results/conditional.csv) · [Labels](first-attempt-results/labels.csv) · [Runner coverage](first-attempt-results/coverage.csv)

### Reproduce

Use the [joint match prerequisites](joint-matches.md#reproduction), the completed JointMatchSim archive and the same local odds from step 05b. Run from the same configured output root.

```powershell
python -m pesisresearch.runner_seeds
python -m pesisresearch.first_attempt
python -m pesisresearch.first_attempt --replicate
python -m pesisresearch.first_attempt_report
python -m unittest discover -s tests
```

The report requires byte-identical Runner1 annual controls, matching fixtures, market prices and results, distinct seed forecasts, valid probabilities, complete policy grids and reconciled ledgers. The printed upstream event metric stays fixed. Use FirstComparison for the results. Only aggregates are published.

All 304 unit tests passed. The first two-model repeat initially requested an absent reference during reporting. The corrected repeat used TryContext as the local reference and reproduced the same forecast file byte for byte. Only completed snapshots enter the report.
