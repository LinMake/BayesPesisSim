# Frozen reference tables

These aggregate CSV files describe prior experiments. Local scripts write into outputs. They never overwrite these references.

- initial.csv covers a historical count-only baseline and development variants. The maintained simulator uses full base occupancy.
- joint.csv and roles.csv give rolling model scores. Year 0 means development in 2023–2024 and year 1 means evaluation in 2025–2026. The external comparator is the previous 22/6 forecast.
- integrity.csv counts matched and missing player rows and aggregate field issues.
- market_comparison.csv uses 442 matches with recorded prices. Year 0 combines both seasons.
- historical_bankroll.csv uses quarter Kelly. Year 0 carries wealth across both seasons. Individual years reset. The historical robust row used joint-model resampling. It is not the paused batting-role bootstrap. The roles row is unfiltered.

The strongest retrospective configuration that ended positive in both years used batting roles, 20% minimum edge and a 10% cap. Its €1,143.79 final account fell to €837.25 without the three largest positive bet returns. It was identified among 88 comparisons. The earlier forecasts used 247,000 trials per match per role variant. The default 1,000-trial configuration is intended for a quick check and near-threshold picks can change. Matching individual historical draws also requires the old batching and seeds.

No raw lineups, game-level predictions, price files or personal folders are included.
