# Runner memory: within-season updating and offseason retention

`pesisresearch.runner_memory` scores one runner skill on resolved runner opportunities. It
leaves the Reach study, the engine and the isolated runner identification benchmark unchanged.
Results are opportunity-level only. There are no match-level performance claims.

## Model

Each row is a resolved opportunity with `game_id, date, year, origin, runner, success, context`.
`context` is a frozen probability of success from a separate forecast. The runner effect theta
shifts its log odds: P(success) = expit(logit(context) + theta). Origin enters only through
`context`, so one skill is shared across bases.

* Prior: theta ~ Normal(0, 0.3²), discretized on 161 equally spaced logit nodes in [-2, 2] and
  renormalized on the grid.
* Evidence: the accumulated Bernoulli log likelihood on the grid, one vector per runner.
* Normalization in log space (max subtraction and logsumexp). The stored vectors are re-centred
  at each date, so long histories cannot overflow.
* Forecast: the posterior predictive mean of expit(logit(context) + theta). A debut runner gets
  the prior predictive, not `context` itself.

## Timing

Group rows by calendar date. Forecast every opportunity on a date from the state at the start of
that date, then ingest all of that date's outcomes. Order within a date does not matter.

* Elapsed time is calendar days between consecutive match dates of the same season on a global
  clock. A midsummer break decays once by its length; there is no separate holiday decay. With
  half-life H days, evidence observed on date t carries weight 2^-((d - t) / H) at date d.
* The day clock stops at the last match date of the season in the input. The offseason has no
  day decay. Each season boundary crossed multiplies all accumulated evidence by the retention
  r once, so evidence from year y forecast in year Y has weight r^(Y - y). A season missing from
  the data, or a runner absent for two seasons, still counts every boundary.
* The frozen arm buffers a season's outcomes and ingests them at the next season boundary.

## Predeclared arms and comparisons

| Arm | Daily update | Half-life (days) | Retention |
|-----|--------------|------------------|-----------|
| Context | no runner effect | | |
| Frozen | no | inf | 1 |
| Daily | yes | inf | 1 |
| Day30, Day90 | yes | 30, 90 | 1 |
| Keep25, Keep50, Keep75 | yes | inf | 0.25, 0.5, 0.75 |

Each comparison changes one component: Frozen vs Context (preseason evidence), Daily vs Frozen
(within-season updating), Day30 and Day90 vs Daily (within-season decay), Keep25, Keep50 and
Keep75 vs Daily (offseason retention). All arms and comparisons are reported; none is selected.
The first season is burn-in and is not scored. Early means strictly before 1 July of the same
year, late is on or after it. The cutoff is fixed before any results are seen.

## Evidence discounting versus a latent random walk

These arms discount evidence: the likelihood is raised to a power below one, the prior never is.
Without new data the posterior shrinks back toward Normal(0, 0.3²) and retention zero returns
exactly to the prior. A latent random walk instead lets theta itself move,
theta_t = theta_(t-1) + Normal(0, q·Δt). Forecasting then convolves the posterior with that
noise: the mean stays where it was and the variance grows without bound, never returning to the
population prior. Discounting resembles a mean-reverting process only approximately and in the
Gaussian case. This study tests discounting only; a random walk would need its own predeclared
variances.

## Real data adapter and reproduction

`adapt(opportunities, forecasts, keys)` merges supplied context forecasts onto opportunities by
`keys` (default `game_id, period, inning, turn, appearance, origin`). Each forecast must carry an
`as_of` timestamp strictly before the match date (00:00 of the date). Missing, duplicated or late
forecasts raise. Never compute `context` from the held-out results.

```powershell
python -m pesisresearch.runner_context outcomes.parquet memory_inputs
python -m pesisresearch.runner_memory memory_inputs/events.parquet memory_inputs/context.parquet
```

Inputs may be parquet or CSV. OPPORTUNITIES holds `game_id, date, year, origin, runner, success`
and the key columns. CONTEXT holds the keys, `context` and `as_of`. The run writes a
`RunnerMemory` snapshot:

* `settings.csv`: arm, prior_sd, daily, half_life, retention.
* `forecasts.csv`: the input columns plus Context and one column per arm.
* `counts.csv`: year, phase, n, successes, dates, runners, unseen (no earlier date for the runner).
* `scores.csv`: year, phase, model and the `metrics.binary` columns.
* `paired.csv`: year, phase, model, reference, component and the `metrics.paired` deltas with
  date-clustered 95% percentile intervals (seed 42, 2,000 resamples).

`year` and `phase` include `all`. Use a new destination directory. The exporter fits the joint study's context-only model
by origin using earlier seasons. It records the last training date as the cutoff.
2021 initializes context, 2022 initializes runner evidence and 2023-26 are scored.
See [validation](runner-validation.md).
