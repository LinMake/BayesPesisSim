# Regulation ending experiments

Run after the [structure and joker experiments](../research-runbook.md) using the same snapshots and environment. The control requires the archived JokerDecisions forecasts. See [results](stopping.md).

```powershell
python -m pesisresearch.stopping
python -m pesisresearch.stopping --clean
python -m pesisresearch.stopping --playoff
python -m pesisresearch.stopping_report
python -m unittest discover -s tests
```

The first command runs Player, Order, Fourth and Rotation. The next two generate the Clean and Playoff comparisons. The report joins all runs by verified fixture sequence, checks the Player control against annual files, checks identical regular-season probabilities for Clean and Playoff, and publishes only aggregates. Single-policy snapshots use their own reference internally. Use StoppingResults for comparative estimates.

## Rule interpretation

Reference the [Finnish federation rulebook](https://www.datocms-assets.com/115766/1765207123-pesapallon-pelisaannot-2026.pdf), especially pages 11, 17–18 and 31. The 2026 wording is a working approximation for earlier seasons. We also checked it directly against reconstructed games. Archived rule exceptions and in-play umpire decisions cannot all be recovered.

Each row below retains earlier changes. The model uses pregame lineups and historical ability estimates. Recorded opening sides, scores and ending labels for the evaluation year only enter diagnostics.

1. Player retains the previous home-first order and four complete innings in each regulation period.
2. Order balances home and away openers across draws and reverses the opener in period two. This avoids giving either side every last batting turn. A fair split approximates an unknown toss decision.
3. Fourth skips the final reply if its side already leads. Otherwise stop as soon as the reply leads. Preserve every run in the winning transition. A transition covers a batting appearance, so runs on separate plays within that appearance cannot be separated. In an ordinary period this change alone cannot change who won that period. Shortening a simulated path can move the random draws used in later periods and tiebreaks.
4. Rotation gives nine regular slots, counting skipped positions. Jokers consume their own slots. Each completed pair of runs resets the allowance to nine after the current regular hitter or after the preceding regular for a joker. With no regular slots left, renormalize the remaining joker weights, falling back to uniform if empty. A skip is bounded at the final available regular. End when no eligible batter remains, unless the latest transition extended the order. Three outs and a winning play still terminate the half.
5. Clean removes only the terminal rows of earlier rotation-candidate halves when estimating the role kernels and the matching conditional tables. The ordinary transition kernel otherwise already samples these endings. Earlier plays remain. Removal is a sensitivity test because the unobserved continuation is unknown and the removed rows can carry legitimate outcomes. Rebuilding the tables changes expected run values and conditional scoring distributions. Player estimates, first-base skill forecasts and joker preferences stay fixed.
6. Playoff lets the replying side in a second-period phase-2 match stop at a tie if it won period one. It can also skip the reply when already tied. The previous period result is simulated. No actual period result enters the forecast.

## Limitations and counters

The study targets regulation only. Extra innings and shootouts retain their earlier implementation. Rare last-batter home runs, free passes, runner availability, substitutions, interrupted hitters and the precise moment of passing the batting right are unresolved in the aggregated transition state. The nine-slot approximation assumes a completed appearance and three available joker slots. Real skips and disagreements between the observed order and cursor can change the legal limit.

Use the [original metric definitions](structure.md). The two extra rows in the structure table count reaching the chase target and additional rotation stops with a nonterminal sampled destination. A simultaneous sampled terminal can conceal a rotation. Historical rotation candidates are reconstructed labels. They are an approximate comparator, not verified legal rulings. See the separate historical counts. An omitted reply creates no half, appearance or scoreless-half observation.

Each policy uses 10,000 draws for each of 900 rolling 2023–26 fixtures. The 898 regulation fixtures exclude the same two special cases as before. Seeds reset per match draw. Paired intervals reflect variation across dates and do not resolve simulation noise or repeated model selection. Use the same corrected two-way odds, annual resets and continuous €1,000 account as the [joker experiments](scorer-policy.md). Only 2025 and 2026 have odds.
