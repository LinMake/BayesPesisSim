# Local data contract

Create config/local.yaml at the repository root with a single setting. Use forward slashes even on Windows.

```yaml
data_root: 'D:/research/Pesapallo/data'
```

The path is an example. The data folder remains external. Only load trusted pickle archives. Python pickle can execute code. The loader maps the old game.Game class to a plain record so the previous project source is unnecessary.

## Inputs relative to data_root

- games/season_catalogue.pickle with seasonseries, series and level. The loader selects level 1, series 1.
- ml/game_results.pickle with game_id, game_result (1 for home win), date, home_team, away_team, season and phase.
- ml/team_id_info.pickle maps provider team IDs to persistent club IDs.
- games/game_info_{season}_{phase}.pickle contains the game records. Each needs id, home, away, starting squads, meta_stats, period and tiebreaker totals and result. See data/loading.py for the provider field names.
- For the audit only, ml/player_id_dict.pickle and player_stats/player_info.pickle supply canonical IDs and official match statistics. The audit is an archive regression against the 2021–2026 snapshot. Updating the source may change its assertions. Inspect differences before changing the expected counts.

## Optional local files inside this checkout

data/odds.csv must contain game_id, day (YYYY-MM-DD in Finland), result (0 or 1), odds_home and odds_away (decimal match-winner prices). Use one row per game. The odds reader checks dates, outcomes, uniqueness and positive decimal prices. Verify team orientation before import. Archived pricing timestamps were unavailable.

data/benchmark.csv accepts game_id and probability for all evaluation fixtures. The probability is for a home win. Supply a frozen external comparator without importing its training implementation.

## Outputs

The default outputs directory is ignored. Set PESIS_OUTPUT before launching Python to isolate different runs. Use a fresh directory when changing archives. Reconstruction produces matches.csv, halves.csv, quality.csv, changes.csv and one parquet file per season and phase in reconstruction/plays. The composite play key is game_id and sequence. Periods 0 and 1 are regulation, 2 is the extra inning and 3 is the contest.

integrity/checked_player_stats.parquet preserves the paired official rows with two recomputed aggregate fields. integrity/review.csv lists residual differences. Missing rows remain separate in integrity/missing.csv. These audit artifacts do not silently replace simulation inputs.

match_sim/value/ contains states, weekly fits, player effects, forecasts, metrics, optional staking ledgers and checkpoints. Rebuilding the model does not require the private odds file. Code and inputs are hashed for bootstrap compatibility. Keep old experimental checkpoints in their original location.
