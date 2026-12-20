# Reach strength, elapsed seasons and individual matchups

The original regulation batter term stays at 100% in every arm. Player is the archived HB3 and player-specific joker benchmark. Reach adds the hierarchical batter first-base outcome from [the hitter study](hitter-method.md). Use the same complete innings, announced starters and standard extra innings in both branches. These experiments do not adopt the alternative rotation rules.

## Fixed comparisons

* R10, R25, R50 and R75 each scale the difference between the player's posterior predictive log odds of Reach and the state and slot background. Player and Reach are the endpoints. All comparisons retain the full original batter term. The percentages describe an effect on log odds, not a percentage of matches.
* Half1, Half2 and Half4 each start from full Reach. For an appearance in year t and forecast year Y its likelihood weight is 2^((t-Y+1)/H), with H in seasons. The previous summer gets unit weight. Keep the 24-state by 12-slot population background, role mixtures and remaining simulator fixed. Refit the shared scale with the discounted evidence. This tests offseason decay only. The first-base labels begin in 2021.
* The runner branch starts from unweighted full Reach regardless of which weight scores best. Run1 adds the runner on first, Run2 adds the runner on second and Run3 adds the runner on third. Arm2 adds the opposing pitcher's effect with a runner on second and Arm3 adds scoring prevention with a runner on third. First-to-second already includes a pitcher term in HB3.
* BatRun, BatArm and RunArm each separately add one pair product to Arm3. No combination is selected using the validation results.

## What the simulator can observe

Use regulation appearances with exactly one occupied base at entry. Fit on usable, linked rows before the forecast year with valid hitter labels, a pitcher and a runner identified in the opening play snapshot. The binary target is at least one run or a nonterminal destination containing a higher base. With only third occupied, this means scoring. This is a joint transition proxy. An out followed by a batter reaching a higher base can look like advancement. A hold counts as no advancement, so the estimate includes tactics and opportunity. There is no claim of identifying a causal speed or pitching effect.

For each origin, estimate separate marginal batter, runner and pitcher logit effects around outs by batting slot frequencies, with two pseudo-observations at the pooled success rate. Use the same discrete zero-centred normal hierarchy and integrated shared scale as Reach. Average each posterior predictive log-odds contrast over 36 contexts. The coefficients in the effects CSV describe offensive success, so negative arm effects suppress advancement. Marginal estimates can absorb teammates, competition and defense. They are not jointly adjusted random effects.

For each pair and origin, forecast past seasons starting in 2022 using only earlier years. Fit a separate logistic regression of transition success with 36 context indicators, all three forecast main effects and the single product. Penalize the coefficients with independent unit normal priors and use only the fitted product term in simulation. Batting ability in this product is the batter's origin-specific advancement estimate. Main batter strength is already included by the engine. Unseen identities get zero shifts.

Track lineup slots by preserving order when all runners and the batter survive without scoring. Otherwise retain just a newly occupied first when first was empty and no run scored. Clear uncertain identities, including after any scoring transition. This deliberately sacrifices coverage. Even on identified plays, skips, substitutions and a starter batting again can make slot identity approximate. The coverage table counts simulated lone-base appearances, including repeated trials. They are not independent historical samples.

Combine eligible shifts additively on the log-odds scale. Multiply the existing Reach rejection probability by exp(min(0, shift)) on success and exp(min(0, -shift)) on failure. This gives the intended odds multiplier while retaining complete joint transitions. Multiple occupied bases and extra innings receive no additional adjustment.

## Reproduction

Use the existing research environment and prior HitterSim inputs. Run in order from the project root with src on PYTHONPATH.

```powershell
python -m pesisresearch.reach_decay
python -m pesisresearch.matchups
python -m pesisresearch.matchup_report
python -m unittest discover -s tests
```

Use the latest completed AbilityComparison snapshot. The report checks both archived controls, the tracking placebo and all bankroll grid entries. The console event score measures a frozen upstream component. Use the metrics CSV for actual match evaluation. Each run uses seed 42 and 10,000 trials per match. Calendar-date paired percentile intervals condition on the simulated forecasts and omit refitting, seed variability and selection across experiments. The 2023–26 folds have been inspected repeatedly and are exploratory. Confirm any proposed change on future fixtures before deployment.
