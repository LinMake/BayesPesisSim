# Simulation precision

`pesisresearch.simulation_precision` measures how much Monte Carlo noise moves paired accuracy
contrasts and bet decisions. It reads repeated forecasts and does not change any simulation, seed,
betting or stopping rule. Historical results are pending.

## Input

One row per fixture, model and random stream:

| column | meaning |
| --- | --- |
| game_id, day, year, result | fixture key, local date, season, home win 0/1 |
| model | forecast name, for example HB3 or Context |
| seed | identifier of an independent random stream (the synchronized offset) |
| trials | simulated matches behind `prob` |
| prob | home win probability |
| odds_home, odds_away | optional decimal prices, both or neither |

`validate` refuses: missing columns, missing values, probabilities outside [0, 1], results other
than 0/1, non-integer or non-positive trials, duplicate fixture × model × seed rows, an incomplete
fixture × model × seed grid (no inner join is taken, the missing cells are reported), day, year,
result or price conflicts within a fixture, different trial counts within a seed, one price
without the other, prices that are not finite decimals above 1, and two seeds that are exactly
equal everywhere. Fixtures with both prices missing are kept for accuracy and only counted as
unpriced in the decision tables.

## Output tables

- `seed_scores`: model, seed, n, log_loss, brier, auc, accuracy for each stream.
- `pooled_scores`: the same metrics on trial-weighted seed-averaged probabilities, the averages
  of per-seed metrics (`mean_seed_*`) and `pooling_gain` = mean seed log loss − pooled log loss.
  Averaging probabilities before scoring is not averaging losses; the gap is non-negative.
- `paired`: model, reference, fixtures, days, seeds; `{log_loss,brier}_seed_{mean,sd,se,min,max}`
  and `_seeds_better` from the per-seed paired deltas (between-seed Monte Carlo variation);
  `pooled_{log_loss,brier}_{delta,low,high}` from `metrics.paired`, a 95% date-cluster bootstrap
  on seed-averaged probabilities. `fixtures` counts fixtures once; repetitions are never treated as
  extra fixtures or extra bootstrap units.
- `spread`: per fixture and model, seeds, mean, sd, low, high, range and the binomial standard
  error `sqrt(p(1-p)/trials)`. `spread_summary`: mean and median sd, 95th percentile and maximum
  range, mean binomial se and `sd_ratio`. A ratio far below 1 suggests reused streams.
- `decisions` (priced only): home, away and skip counts over seeds, `changed`, `reversed` (both
  sides chosen), the decision on pooled probabilities and the share of seeds that agree with it.
  `decision_summary`: priced, unpriced, changed and reversed fractions, agreement, pooled bets,
  mean and sd of bets per seed, edge. Without prices both tables are empty.

Decisions follow `betting.bankroll.settle`: take home if `odds_home * p >= odds_away * (1 - p)`,
otherwise away, and bet when `kelly` gives a positive stake at the minimum expected edge
`p * price - 1 >= 0.10`. Codes are 1 home, −1 away and 0 skip, as in `noise.paths`. No staking or
bankroll path is evaluated.

## Independent streams

`event_study.run` passes `seed + year` to the engine. `second.synchronized` then sets
`year = seed - 42` and starts the season at `100_000_000 + offset + (year - 2023) * 10_000_000`;
fixture i, trial r of that season uses `first + i * trials + r`. Consequences:

- The run label is not part of the stream. Two labels with the same offset repeat the same draws.
- Changing the base seed does not create a new stream. Seed 43 maps 2023 fixtures onto the 2024
  range of seed 42 (and fails for 2026); other values fail the range check.
- Offsets closer than the used span overlap. Offset 10_000_000 reuses next season's draws.
- Changing `trials` changes which integers each fixture uses but still overlaps the same range.
- Models inside one run share their draws deliberately. That is the pairing, not a replication.

`streams(offset, counts, trials)` lists the integer seed range per season and `check_streams`
refuses overlapping ranges. Existing runs use offset 0 (`Second`, `Third`) and 100_000_000
(`--repeat`), covering [1e8, 1.4e8) and [2e8, 2.4e8). New replicates should use offsets
`200_000_000 + k * 40_000_000`, k = 0, 1, ..., which never overlap each other or those runs and
stay below 2**32 for k ≤ 98. Supply the offset as the `seed` column.

## Private-data run plan

1. Paired models: HB3 as reference against one stage (for example Context) in each run, so both
   share common random numbers. One stage per comparison.
2. Disjoint seed ranges: at least five replicates, offsets 200_000_000, 240_000_000, ...,
   360_000_000, each with 10_000 trials (the synchronized limit is trials × fixtures ≤ 10**7 per
   season):

   ```
   for k in 0 1 2 3 4; do
     python -m pesisresearch.simulation_precision replicate --base 2 --model Context \
       --trials 10000 --offset $((200000000 + k * 40000000))
   done
   python -m pesisresearch.simulation_precision report --models HB3 Context --reference HB3 \
     --runs SecondStream200000000Context=200000000 SecondStream240000000Context=240000000 \
            SecondStream280000000Context=280000000 SecondStream320000000Context=320000000 \
            SecondStream360000000Context=360000000
   ```

   `replicate` is `second.py --repeat` with an explicit offset; labels are
   `{Second|Third}Stream{offset}{model}`. `report` reads each latest completed run's
   `{year}_{model}.csv`, `forecasts.csv`, `prices.csv` and `manifest.json` and writes a
   `SimulationPrecision_*` snapshot with `streams.csv` and the tables above.
3. Failure checks, each a hard error: base seed other than 42; repeated or overlapping offsets;
   annual files missing or with different fixtures from `forecasts.csv`; annual probabilities not
   exactly equal to the `forecasts.csv` column; price dates or results that conflict; an incomplete
   grid across runs (different fixture sets or models); different trials within a run; two seeds
   identical everywhere. Inspect `sd_ratio` near 1 and the HB3 log loss across seeds: the stage
   selection is deterministic, so only the Monte Carlo draw should change.
4. Interpretation: a stage beats HB3 only if the pooled bootstrap interval excludes zero and the
   between-seed sd is small next to the pooled delta. Report `decision_summary.changed` at the 10%
   edge as the share of priced fixtures whose bet depends on the stream.

## Tests

`python -m unittest tests.test_simulation_precision -v` covers identical controls, opposite seed
effects, pooling before scoring, trial weighting, prices around the threshold, side reversals,
missing pairs, conflicting results and dates, invalid and missing prices, invalid inputs,
duplicated streams, stream ranges against `second.synchronized`, and the annual CSV adapter.
