# Multiple outs, wounded runners and accumulating outs

Continue after the [third-out study](turn-method.md) with the same archive, environment and output root. See [results](removals.md).

```powershell
python -m pesisresearch.removals
python -m pesisresearch.removals --single
python -m pesisresearch.turn_report --removals
python -m unittest discover -s tests
```

RemovalResults contains aggregate publication tables. RemovalSim and SinglePlaySim store private predictions. The annual Pair controls must reproduce TurnSim byte for byte. The report checks game IDs, outcomes, return activation, run totals, exposures by outs and the identity that total outs equal appearances with any out plus appearances with two or more plus appearances with three. Each policy uses 10,000 draws on each of 900 rolling 2023–26 fixtures. Player is an archived reference. The same 898 fixtures are eligible for the regulation analysis.

## Recorded outcomes

- A transition spans one batting appearance. Sum outs across its event rows, capped at three cumulative outs. Separately check the largest out increment on any single recorded row. A multi-out appearance can consist of separate single outs. A row is the resolution of the recorded feed and may bundle actions.
- Parse the exact action haavoittui using the aligned actor ID. Count a wounded batter separately. A different actor supplies the runner label. Do not equate loss of occupancy with a wound. An out and a wound may occur in the same appearance. Skip ambiguous wound records and exclude affected appearances from the wound calibration. Keep their independently recorded outs.
- Use the earlier remaining-slot replay. Unknown initial skips, interrupted hitters, the choice of three joker slots and invalid remaining counts limit interpretation. Full historical totals include all reconstructed appearances. Remaining-slot summaries include counts 1 through 12 only. See [replay checks](removal-replay.csv).

## One adjustment at a time

Use earlier seasons only, starting in 2021. Refit for each annual fold. Keep the existing Pair model, batter estimates, return logic and inning rules. Estimate an empirical background by starting base and out state using earlier usable transitions with rotation-candidate terminal rows removed. Apply the Pair probabilities of acceptance to this distribution and average over earlier run parity in the remaining-batter band. This background approximates the simulator, which also conditions on particular players and roles. Start with the same five bands as Depth.

1. **Multi** changes the odds of drawing a transition adding two or more outs. Match the earlier band-specific frequency using 50 equivalent prior observations, bounding the log odds adjustment to ±1.6.
2. **Runner** retains Multi and adds a wounded-runner adjustment. Estimate the probability q of at least one wounded non-batter given the starting state, run increment and destination. Use the same regularization on the log odds adjustment g. Multiply each destination weight by 1 − q + q exp(g). The resulting conditional probability is q exp(g) divided by that multiplier. The wound is integrated out. A simulated destination remains a complete play with its original outs and runs. A sparse or unseen destination has limited information and no new outcome can be generated outside the existing support.
3. **Accum** retains Runner. For each exact count from two to six batters remaining and each starting state, match mean outs added per appearance. Shrink toward the preceding distribution with 60 equivalent observations. Multiply the probability of adding k outs by exp(d k) before normalization, with d bounded to ±0.8. Positions outside two through six have unchanged weights, but the situations reaching them can change.
4. **SinglePlay** is a separate sensitivity test against Pair. Replace the broad multi-out indicator with the probability that a single event row added two or more outs conditional on the transition. Integrate the label as for Runner. The runner and accumulation adjustments are disabled. The wound diagnostic in this branch uses the unadjusted wound frequency within each destination and does not model within-destination association with a multi-out row.

[Annual parameters](removal-params.csv) repeat band-level coefficients for each remaining count. [Single-play parameters](removal-single.csv) repeat the band sample size as well. The settings were chosen for shrinkage before comparing betting returns. No test-year observations enter fitting. The hypotheses arose from repeated inspection of the same evaluation years.

## Reading the comparisons

[Depth counts](removal-depth.csv) use n for appearances and zero, one and two for outs at the start. The outs column counts appearances adding any out. The added column sums the number of outs. Multi includes triples. Wound and both are expected counts of appearances involving a wounded runner and of those with at least one out. For simulated paths, terminal transitions count as reaching three outs. A few unresolved historical endings make this approximate. Aggregating the depth table over remaining slots omits invalid historical counts. [Full structural distributions](removal-structure.csv) include those appearances.

For two to six remaining, divide one plus twice two by n for mean starting outs. Compare both the exposure mix and subsequent outs per appearance. A better transition rate alone need not resolve differences inherited from the beginning of a half. Paired intervals use match dates and do not account for all Monte Carlo variation or repeated model selection.
