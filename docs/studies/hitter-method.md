# Hierarchical Bayesian batter abilities

Use the same archive, environment and output root as [early batting](early-method.md). Required controls include JokerDecisions and StructureReport.

```powershell
python -m pesisresearch.hitter
python -m pesisresearch.hitter_report
python -m unittest discover -s tests
```

HitterSim holds private forecasts. HitterAudit holds individual simulation counters and aggregate player diagnostics. HitterResults contains aggregate publication tables. See [results](hitter.md).

## Definitions

Link the 2021–26 regulation event feed to reconstructed appearances by game, period, inning, batting half and appearance number. Register reaching first when a recorded post-event snapshot has the current batter on first. This includes free advances and can miss advances that bypass a recorded first-base snapshot. It does not measure reaching any base. Match paloi actions and haavoittui to actor IDs. Remove nonmovement markers such as laiton before aligning the lists. Exclude ambiguous links and conflicting own out and wound flags. The [label audit](hitter-labels.csv) gives raw counts before exclusions. They can overlap.

Use three ordered splits so earlier batter outcomes retain their probability when adding a later trait to the direct model.

1. Reach estimates the probability of observed first-base occupancy by the batter.
2. AvoidOut estimates avoiding a batter-attributed out among appearances without that reach.
3. AvoidWound estimates avoiding a batter-attributed wound among appearances without reach or a batter out. The residual includes interruptions, other outcomes and unrecorded actions. It does not always represent productive batting.

These conditional abilities do not measure marginal player percentages. A runner making an out need not imply the batter made one. Estimate using earlier usable appearances. The evaluation uses clear observed starter appearances, excluding substitutions and the two special regulation exceptions. Scoring actual opportunities measures conditional skill given the recorded situation. Only simulated states enter match forecasts.

## Model

Each year, refit from 2021 through the preceding season. For each split estimate a context probability by the 24 starting states and 12 lineup slots. Shrink each slot to its state mean with 40 equivalent observations and apply half-count smoothing to the state probability. These background rates are treated as fixed estimates.

Given that background, the log odds equal the context logit plus an individual batter intercept. Conditional on a shared scale, each intercept has a zero-centred normal prior. Give equal prior mass to scales 0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50 and 0.70. Integrate individual effects over 161 equally spaced nodes from −2 to 2 with normalized prior weights. Multiply the marginal likelihoods across players to estimate the posterior scale distribution, then average the individual predictive probabilities across both grids. [Annual summaries](hitter-hyper.csv) give posterior mean scales and player support. A batter without earlier opportunities in a split uses the context probability. Each trait is fitted separately. All earlier appearances have equal weight.

## Integration and limits

Keep the archived Player model fixed, including its original full regulation innings, existing batter and team effects, HB3 first-to-second advancement and joker preferences. These estimates can overlap with the new skills. Each variant adds one conditional probability to the previous variant. For reach r, out avoidance a and wound avoidance w, the four direct outcome probabilities are r, (1−r)(1−a), (1−r)a(1−w) and (1−r)aw.

For each historical role, starting state and joint destination (runs and next state), estimate the mixture of the four outcomes. Shrink to the pooled mixture for that state and destination with 15 equivalent observations. For a simulated starter, average player-to-context probability ratios over that mixture. Weight the existing transition draw by this factor using rejection sampling, retaining intact transitions and the original support. Destinations without evidence receive a neutral factor before normalization. The resulting match distribution need not have the same probabilities as the direct classifier. Use the prespecified lineup even if a substitution later occurred. Adjust regulation only. Do not interpret upstream advancement diagnostics as the new batter forecasts.

The direct comparison scores each trait against context alone. Match comparisons use the Player control and the immediately preceding variant, with paired date intervals. Each replication restarts its seed. Rejected draws can desynchronize later events within a replication. Four repeatedly inspected seasons give exploratory evidence. Selection uncertainty, Monte Carlo variation, label errors and unmodelled opponent effects remain. Individual histories and prices remain local.
