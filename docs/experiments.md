# Miesten Superpesis Bayesian match simulation

## Decision

Keep the 24-state joint model as a forecasting challenger. Preserve the frozen 22/6 comparator. The data do not establish a repeatable positive betting return. In particular, keep the 2027 season for prospective validation before changing thresholds or claiming a stable market edge.

## Design

The local archive has 1,351 games in 2021–2026. Warm-up uses 2021–2022, development uses 452 rolling forecasts in 2023–2024 and evaluation uses 448 in 2025–2026. The 2025 and 2026 seasons have already informed other project work. Later experiments in this study followed inspection of those results and should be treated as exploratory. The earlier forecasts update when new dates become available. They are never refitted with a future result for that prediction.

The archived lineup and starting pitcher are assumed available at prediction time. There is no independent timestamp confirming when each lineup or quoted price was available. These are historical simulations with no real orders. No live scraper or original data was changed.

## Data quality

The 2021–2026 replay matched all period scores and winners. Strict batting-order filtering retained only 9,435 of 21,010 non-contest half-innings from 663 games. Mean runs fell from 0.835 to 0.794 and the frequency of three or more runs fell from 9.54% to 8.52%. The movement screen retained 19,001 halves averaging 0.787. These retrospective filters change the population. Use the full archive where possible.

Of 677 within-inning jumps between regular batting positions, seven coincided with a recorded substitution for that side. 403 had runners on base. The archive alone cannot determine every cause. Incomplete skip records, interruptions and stale order snapshots are possible. No missing players were invented. The plate-appearance extraction retains 187,697 announced appearances, 17,545 runs and excludes seven outs with no announced appearance. The main transitions omit 294 censored winning turns at their final appearance. Alternatives treating that play as terminal or imputing the next state changed evaluation log loss by less than 0.0003. The imputation is a sensitivity test only.

## Model construction

1. A 12-state simulation uses occupied-base count and outs. Empirical conditional transitions are tilted with approximate Bayesian success estimates for venue, offense, opposing defense, pitcher, lineup and form. The 20 variants compare decay, shrinkage, additional predictors and data screens. For this family the candidate was locked on the first 1,500 simulations using development scores only.
2. The 24-state simulator tracks which bases are occupied and the out count. Each appearance jointly changes runs and the next state. Run expectancy comes from solving the absorbing Markov system. Changes in expected runs are the observed runs plus the next state's expectation less the previous state's expectation. The 2021 transition table initializes the warm-up. Subsequent tables use earlier seasons. The model calculates a full half-inning run distribution, then combines halves into periods and resolves regulation, extra innings and contests separately. It accounts for the two special 2023 one-inning continuations and the 2024 regular-season rule change.
3. The joint model uses a Gaussian approximation to the run-value likelihood. Prior means are zero, with shrinkage for team attack and defense, opposing pitcher, individual batters, home advantage, home-club venue proxy, season and league level. The venue proxy identifies the home team and does not resolve stadium changes. A 365-day power-prior half-life discounts past observations. Weekly cutoffs use strictly earlier dates, sometimes omitting up to six days of available games. Batter exposure weights come from 2021–2022 batting positions. Correlated Gaussian estimates for both sides are integrated by quadrature. The development-selected candidate scales the effects by 1.2. The exact transition kernel is empirical, with an exponential tilt on run value. This is a partially Bayesian simulator. Transition probabilities and managerial policies are not jointly sampled with all latent parameters.
4. Adding batter estimates improved development log loss from 0.54977 to 0.54689. The venue and season terms together reduced it to 0.54652. A role-based extension draws joker usage and empty-base skips from prior seasons, tracks a batting cursor and applies individual batter offsets and batting-role transitions. 247,000 simulations per fixture per variant reduced simulation noise. Mean absolute change from 145,000 simulations was 0.055 percentage points for roles. Batting interruptions, substitutions and rotation endings remain approximations. The model simulates full scoring opportunities even if a real winning side could end play early, so expected runs are not directly comparable to official totals.
5. The main contest approximation uses one-run successes. A separate model allows double runs, observed 42 times among 2,740 recorded pairs. Its test log loss was 0.53838 compared with 0.53829. Context experiments mapped 454 raw batting and pitching IDs to 413 project identities, with all 24 lineup players distinct in each match. There were 1,337 travel distances. Missing travel and recovery values were centered or imputed. Rest improved later log loss but weakened development. Travel, playoff and third-base interactions were inconsistent.
6. The market pool puts a Beta(2,4) prior on the simulator share in log odds, numerically integrates over that share, and updates only after each match date. It uses normalized two-way prices. That rule was explored after earlier backtests. It is not an untouched holdout.

## Forecast results

Lower log loss is better. The historical comparator is the original column in the archived Bayesian lineup forecasts.

| Forecast | 2023 | 2024 | 2025 | 2026 | 2025–26 combined |
|---|---:|---:|---:|---:|---:|
| Frozen 22/6 | 0.52589 | 0.56719 | 0.54008 | 0.54836 | 0.54418 |
| Joint model | 0.50809 | 0.57728 | 0.53470 | 0.54194 | 0.53829 |
| Joint and 22/6 equally weighted | 0.51119 | 0.56827 | 0.53344 | 0.54132 | 0.53734 |
| Batting roles | 0.50784 | 0.57923 | 0.53423 | 0.53908 | 0.53663 |

The batting-role version scored slightly worse on development than the joint model. All four models show substantial season variation. The joint model forecast an average 56.4% home win probability in 2026 against 50.9% observed.

On 442 matched odds records (220 in 2025, 222 in 2026), market probabilities scored 0.53760 and the sequential pool scored 0.53581. The paired 95% weekly bootstrap interval for the pool minus market was about −0.0062 to +0.0029. Both signs remain plausible. No interval accounts for choosing among many experiments.

## Bankroll and risk

Quarter Kelly uses the larger of the two expected returns, price times probability minus one. The stake is one quarter of that return divided by decimal odds minus one, subject to the cap. Bets use opening wealth for that day with proportional scaling if total exposure exceeds the balance. Year 0 in risk.csv is the continuous €1,000 account across both seasons. Individual years reset. In model scores files, year 0 instead denotes 2023–2024 development and year 1 denotes 2025–2026 evaluation.

The uncertainty rule uses 2,000 Bayesian bootstrap refits with independent exponential weights on historical matches. All plays in each match share its weight. The kernel is fixed and accommodates two-run contests. The average standard deviation of home win probabilities was 5.16 percentage points. For a home bet use the 10th percentile and for an away bet use one minus the 90th percentile. A side is eligible only when its conservative forecast exceeds the threshold, and the same forecast sets the stake. This is sensitivity to the training sample, not the probability of a profitable future bet.

At 15% minimum expected return and a 5% cap, 23 conservative bets yielded €1,027.77, with 16.7% maximum drawdown. Independent year-end balances were €1,122.34 and €915.75. Removing the three largest positive bet returns and recompounding gave €866.50. Resampling observed calendar weeks produced a 95% range of €724 to €1,484. The small number of bets makes this especially uncertain. The outlier Sotkamo–Joensuu, game 128899, has prices 1.60 and 3.41, implying a 108.9% payout. It was retained as entered and separately excluded. This did not change the conservative 15% result. The no_outlier column drops its settlement with forecasts held fixed. No commissions, taxes, odds movement, availability limits or execution delays are modeled.



Of 88 combinations, only the batting-role model with a 20% minimum edge and a 10% cap finished positive in both years. It placed 61 bets, winning 21. Continuous final wealth was â‚¬1,143.79. Maximum drawdown was 37%. Removing the three largest positive bet returns left â‚¬837.25. Its 95% resampled calendar-week range was â‚¬482â€“â‚¬2,752. No combination remained above â‚¬1,000 after removing its three largest wins. This comparison used the evaluation years and is exploratory.
