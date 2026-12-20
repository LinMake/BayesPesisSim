# Third outs, returning hitters and two-run extensions

Continue from the [rotation study](rotation-method.md). Use the same environment, input snapshots and output root.

```powershell
python -m pesisresearch.turns
python -m pesisresearch.turn_report
python -m unittest discover -s tests
```

TurnSim holds forecasts, TurnAudit has local counters and TurnResults contains the aggregate publication tables. The report checks all annual Depth forecasts byte for byte against RotationSim. The Player benchmark is reused from StoppingSim. See [results](turns.md).

## Historical checks

Join the reconstructed event feed to appearances by fixture, period, inning, batting half and appearance number. On each event, count the change in completed pairs using the half's runs before and after the event. Compare the sum to completed pairs inferred from appearance totals. Check runs and outs separately. These comparisons test aggregation within a common source. They cannot independently validate the original feed or establish whether a batter had already become a runner at the instant of scoring.

For a third out ending a regular batter's appearance, compare the next half's first regular with the previous batter and slot within the same team turn and period. Opening jokers do not consume the regular position. Omit cases with no observed next regular. The descriptive interruption flag requires hit number one or two and a nonempty actor list excluding the batter. It is an imperfect indicator. Missing hit numbers stay in the comparison group. Estimate the return probability from observed same-player and same-slot returns, independently of this flag.

## Sequential experiment

Use the [previous stopping rules](stopping-method.md). Only regulation changes. All forecasts use 10,000 simulated matches per fixture, 900 fixtures across four annual folds, and the same seeds per replication. The two special fixtures remain outside the 898-match structural audit. Refit before each season using usable 2021-onward regulation appearances from strictly earlier seasons. A next-half label becomes training information only after the season. No realized future play, hit number or actual next batter enters a forecast.

1. **Depth** retains the general risk of an out by remaining-batter band.
2. **ThirdOut** gives terminal draws their own odds adjustment by the 24 base/out states and five remaining-batter bands. A terminal draw is a proxy for the third out after removing rotation-candidate terminals. Estimate the background from earlier state transitions weighted by Depth. Shrink the observed frequency toward that background with 35 equivalent observations, and bound log odds changes to ±1.6. Preserve joint draws with both runs and outs.
3. **Return** adds a chance for the same regular slot to resume. Within slot and starting state, shrink toward the slot's overall return probability with 30 equivalent observations. Mark that regular as pending. The next played half can start with jokers but cannot skip the pending regular. Clear the marker after that batter. Do not carry it to the next period. Predicted assignments include cases in which the reply is later unnecessary. A pending assignment is not proof of an observed return. Ordinary skips can also bring a batter back.
4. **Pair** adjusts the odds that the appearance crosses at least one two-run boundary. Use the same state and remaining count bands, splitting even and odd runs so far. Shrink toward the ThirdOut-adjusted transition background with 50 observations and the same log odds bound. Keep the existing nine-slot reset after each pair. The pair count and the number of appearances crossing a boundary differ when multiple pairs are completed at once. A crossing on the third out cannot provide another batting opportunity.

The three shrinkage strengths and bounds are research choices. No betting outcomes were used to tune them. Within a state, rejection sampling weights complete destinations. A change to one factor can alter other marginal rates. The fitted background pools slots and differs from the specific player-adjusted draw. Upstream tagged success and attempt estimates do not account for acceptance, so the structural report uses realized transitions instead. Random draws diverge within a replication when a transition is rejected or an interruption sampled.

[Turn depth](turn-depth.csv) counts only valid remaining slots. The two column counts starts with two outs and third_two counts terminal outcomes among them. Historical third outs require actual outs. The simulator uses a terminal transition, with a few ambiguous historical endings left in the kernel. [Structural totals](turn-structure.csv) include all regulation appearances. Compare pair_plays with the matching historical count. Read assigned_returns as pending markers. [Replay totals](turn-replay.csv) give the event checks, including pair crossings counted with multiplicity. Exploratory paired date intervals do not capture all simulation noise or repeated model selection.
