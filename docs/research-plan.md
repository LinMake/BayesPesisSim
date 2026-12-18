# Research plan for the Miesten Superpesis simulator

## Research question and commitments

How far back should we look for evidence about a game situation, a team and a player? A long archive can estimate what usually happens with two outs and a runner on second. It says less about a particular player's form today. Estimate those three sources separately. Never add nested league, team and player counts as though they were independent.

The historical target is the home team winning the entire match including tie breaks. Forecasts assume the announced lineup is available. Preserve the frozen 22/6 comparator and the current batting-role simulator. Keep 2027 for a prospective evaluation. The 2023–26 outcomes have already influenced development, especially the two seasons with prices. Describe subsequent comparisons on them as retrospective.

Milestones 1 and 2 provide diagnostics and a frozen reference run. They leave the source archives, training horizon and estimator unchanged. Read [the runbook](research-runbook.md) before running them.

## Protocol for every change

1. Give the experiment an ID and a completed parent snapshot. Write down one hypothesis, the one change, the main metric, eligible games, tuning years, compute budget, seed and known risks before examining results.
2. Hold the remaining pipeline fixed. Use identical fixture IDs, event eligibility, information cutoffs, prices, simulation budget and random streams whenever possible. Report exceptions and give both common-fixture and full-coverage results if coverage changes. Adding older observations and changing the prior are separate experiments.
3. Save predictions, configurations, input and code hashes, calibration curves, excluded rows and bankroll ledgers. Reproduce the parent before interpreting a change. Estimate simulation variability with repeated seeds for finalists. Common seeds can still diverge after different sampled actions.
4. Evaluate the four levels below. Where a forecast is unavailable say so. Require a simulator comparison for every completed event model. Do not select settings by the highest historical bankroll.
5. Inspect year-to-year differences and failure cases. Test an interaction with a separate two-by-two comparison only when warranted. Remove one component at a time from the final combination to see if its contribution survives.
6. Record keep, reject or investigate, including negative findings. Prefer simpler models when gains are uncertain. A structural correction can merit retention on correctness grounds with its cost disclosed. Commit the written conclusions and experiment configuration only. Keep all private data and predictions local.

## Chronology

| Years | Intended use, conditional on audit |
| --- | --- |
| 2005–12 | Initial population estimates and history |
| 2013–17 | Early rolling experiments |
| 2018–22 | Temporal tuning and prior selection |
| 2023–26 | Four separate rolling evaluation years |
| 2025–26 | Additional evaluation against actual two-way prices |
| 2027 | Timestamped prospective predictions before any outcomes |

For each evaluation year Y start with eligible observations from earlier years. Refit on the predeclared schedule, adding only earlier completed fixtures. Exclude the entire forecast day and all later games. Learn encodings, aliases that depend on performance, shrinkage, temporal parameters, eligibility rules and calibration only from information available at the cutoff. Compare a frozen preseason estimate with in-season updating in separate experiments. No full-season aggregates as forecasting inputs. Phase and early/middle/late labels used for retrospective reporting need not be known before a game.

H00 uses 2021–22 as initial history, previous-season transition tables, weekly ability updates, 365-day half-life, the existing annual simulation seed convention and 1,000 trials per match under the current configuration. The archived high-trial roles result is a separate historical reference. See [prior experiments](experiments.md). Historical 22/6 predictions are an external comparator, not a reconstruction of its training.

## Four evaluation levels

1. **Events.** Report log loss, Brier score, ROC AUC with half credit for ties and fixed-bin expected calibration error (ECE). Include accuracy, prevalence, calibration plots or tables, slope and intercept. For joint outcomes report categorical log loss, summed multiclass Brier, unsupported mass and binary marginal diagnostics. Compare reaching first, each advancement, scoring, outs, wounds, multiple runs and terminal states. Stratify by bases, outs, role, experience, inactivity and team changes where valid.
2. **Players.** Compare expected against official appearances, attempts, successful advances, runs scored and driven in, outs, wounds and joker usage. Include exposure, missing records, bias, MAE and RMSE. Validate attribution before interpreting discrepancies. Separate a player who never appeared from a missing record.
3. **Matches.** Report the same four probability metrics for home wins plus winner accuracy. Compare runs for and against, period wins and draws, super innings, contests, scoring margins and upper-tail frequencies. A small match gain alongside implausible player totals warrants investigation.
4. **Bankroll.** Use real two-way prices only. Start at €1,000, reset separately each year and also carry one continuous account forward. Freeze quarter Kelly, 10% expected edge and 5% maximum per bet without filtering as the common reference. Secondary grid uses quarter, half and full Kelly, 0/5/10/15/20% edges, 5/10% caps, and no filter or 75/90% support where candidate-specific draws exist. Report bets, turnover, profit, ROI on turnover, final balance, maximum drawdown, losing streak, odds, realized returns by predicted edge and top-five win concentration. Inspect exceptional prices and report sensitivity separately without silently changing the benchmark.

Primary paired comparisons use event and match log-loss changes with Brier and calibration as checks. For match losses resample whole local dates, preserving all games and both forecasts on a sampled date. For future event comparisons cluster by game or date. Report mean, median, worst season, standard deviation, seasons improved and early/middle/late and phase splits. Date bootstrap intervals are descriptive. They do not account for every dependency between fixtures, tuning choices or the number of models tried. Do not promote an isolated seasonal gain without investigating it.

## Experiment sequence

Each row describes a series of separate comparisons. The candidate grids are starting hypotheses. Reduce them on earlier folds before examining 2023–26. Avoid a Cartesian search over all stages.

| Stage | Controlled question and candidate changes | Main risk to investigate |
| --- | --- | --- |
| 0, milestones 1–2 | Audit inputs, reconcile historical identities and movements, freeze H00, check scoring and validation infrastructure | Coverage bias, historical rules and circular validation |
| H00–H05, milestone 3 | Move the first season from 2021 to 2019, 2017, 2015, 2010 and 2005. Change population transitions, run expectancy, role tables, tactics and individual history in separate branches before combining | Changes in scoring and record definitions. Older observations may help rare states while hurting current players |
| E00–E05 | First-to-second advancement, then reaching first. Start with league frequency and successively add outs, full base occupancy, batting role, home advantage and season context | Base occupancy does not prove an attempted advance |
| T | Compare equal weighting with half-lives 30, 60, 90, 180, 365, 730, 1095, 1825 and 3650 days. Compare calendar and opportunity time. Retain fixed-game and fixed-attempt references | Short windows can exaggerate noise or inactivity |
| B | For a binary outcome give successes and failures prior counts μκ and (1−μ)κ. Hold μ and decay fixed. Try κ of 2, 5, 10, 20, 50, 100, 200, 500, then estimate κ on past folds | Reusing an individual's observations in a prior. Weighted counts need uncertainty checks |
| HB | Add partially pooled effects for batter, runner, pitcher, defense, offense, actual stadium and season in turn. Use a logit link for binary events | Confounding between teammates and opponent quality. Existing park effect is a club proxy |
| W | Test calendar decay, slower or faster winter decay, explicit retention and extra off-season variance separately. Only then add Talvisuper with weights 0, .25, .5, .75 or a learned transfer effect | Winter participation and competitiveness differ |
| S | Add regularized recent deviations to persistent ability. Long/short day pairs of 365 with 14/30/60, 730 with 30/60/90 and 1825 with 30/90 | Double-counting recent evidence and fitting noise |
| D | Static baseline, random walk, mean reversion, separate form, skill-specific volatility, winter transitions and pooled player volatility | Weak identification and expensive refits. Forecast by filtering without future smoothing |
| M | Independent skills, general offense, shared advancement, role-specific priors, regularized covariance and low-rank factors | False transfer between specialization, power, advancement, out avoidance and running |
| C | Introduce one context variable per experiment. Weather, stadium, travel, recovery, workload, referees, expected attendance, prior prizes, phase, incentives, other divisions and spatial effects | Availability timestamps and missingness. Use prior awards only, and real pregame estimates for attendance |
| N | Last, test small temporal encoders or strongly regularized neural corrections to Bayesian log odds | Correlated events exaggerate effective sample size |

### Event design before E00

Define the unit as a batting appearance or an explicitly recorded attempt and never mix them. Distinguish attempts, strategic non-attempts, unresolved records, outs, wounds, scores and continued play. Estimate attempt and conditional execution separately only when the feed reliably distinguishes them. Otherwise learn observable joint movements given the starting state. Track runners by identity, allow multiple simultaneous consequences and reject impossible transitions. Validate chronology around skipped batters, substitutions, jokers, interrupted turns and walkoffs before fitting tactical choices. Test corrected batting order, inning order, period stopping rules and contest handling one change at a time. Consult [rules and unresolved cases](roadmap.md).

For a later hierarchical model an example logit is situation baseline plus batter and runner ability minus pitcher and defense strength. Weight an observation aged d days by 2^(-d/h). Estimate separate h for population, team and player only when earlier comparisons justify doing so. Link skills through a regularized joint prior and estimate their persistence on prior seasons. Treat player aliases and division strength as separately versioned inputs. Use transfers to estimate cross-division relationships.

### Experiment record to copy for each new candidate

- ID, parent snapshot and commit, author, date and status
- Hypothesis, mathematical change, unchanged components and expected disadvantage
- Data sources, inclusion criteria, denominators, overlap, missingness and timing assumptions
- Folds, tuning history, hyperparameters, prior sensitivity, seeds, runtime and memory
- Event, player, match and bankroll tables with parent deltas and uncertainty
- Failures by season, tactical situation and player history, plus simulation variability
- Decision, remaining risks and the next single change
