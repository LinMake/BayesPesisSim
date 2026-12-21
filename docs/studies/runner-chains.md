# Runner identity across a half-inning

`pesisresearch.movement_chains` feeds runner identity estimates forward until the end of each half. #3 (`movement_model`) scores one appearance at a time, starting from the correct pre-play identities. Here every estimate starts from its own previous estimates. Historical results are pending.

## Paths

Rows are the movement rows export (#1). They are read in the order game_id, period, inning, turn, appearance. Duplicate keys raise. Each batter is identified by an appearance token, the appearance number, which is unique within a half. Three paths run side by side, and all of them clear at every half boundary.

* **truth** applies the observed src1–src3 labels of valid rows. It is the only path that reads labels.
* **sampled** sees only the accepted (s, item) sequence and its own previous estimates. For a key in the lookup it draws one complete joint assignment by inverse CDF. If the key is missing it uses the conservative `conditional.next_owners` codes, so a missing key gives the same result as in #2. The source code -1 marks an unknown runner.
* **next_owners** is conservative tracking throughout.

The random generator for each half is `SeedSequence([seed, game_id, period, inning, turn])`. One uniform is drawn per appearance, whether or not it is used. The estimates therefore do not depend on which other games are present, on the row order of the file, or on any label. A malformed lookup assignment raises.

## Scoring

After each tracked transition, every occupied destination base with traceable truth produces one record. The sampled and next_owners predictions are each **known** or **unknown**, and a known prediction is either **correct** or **confidently wrong**. The denominator is `eligible`, all traceable destinations. Truth that is unknown is never scored. An unknown prediction is never correct. Results are reported by year, method, destination base and chain depth, with `all` margins. Depth counts appearances since the true runner batted: 0 means the batter reached on this play, and `5+` pools longer chains.

## Censoring and resets

* **Invalid label.** If the row is invalid, or its labels contradict (s, item), the truth for its occupied destinations becomes unknown. The reason is kept (`invalid:<reason>` or `malformed:<reason>`). A valid -1 label gives `unresolved`. Later valid rows carry this unknown truth along with the runner, so only that runner is censored, until he scores, is out or the half ends. A batter who reaches later is traceable again. The estimate paths continue, because the accepted sequence is intact.
* **Broken sequence.** Several events break the sequence: an appearance number gap (`gap`), a state that differs from the previous item's t (`discontinuity`), a first row with s ≠ 0 (`start`), a row after t=24 (`after_terminal`) and a missing or out-of-range state (`bad_state`). Each one excludes the rest of the half on every path. **The documented reset is the next half.**
* Each exclusion is reported per occupied destination base, with base 0 when no usable item exists. Exclusions are not in any denominator.

## Why conditioning on accepted items is diagnostic only

Both estimate paths are given the historical item sequence. In simulation the item is drawn by the engine, and with matchups the identity estimate changes the acceptance of later items (`advance_accept`). That feedback is missing here. Item errors and identity errors cannot compound, and every half has its real length and its real number of runners. The result measures identity drift under perfect transitions. It is not a forecast of simulated accuracy and not a validation of the simulator. It must not be used to choose the lookup, min_support or the seed on the 2023–26 folds. Lookups are fit strictly before each year, but the evaluation still uses within-year observed states, and those folds have been inspected repeatedly.

## Private-data validation

Export #1's rows (for example `rows.parquet` from the RunnerMovements snapshot). #3's `movement_model` must be importable, because `fit_lookup` is imported only when the command runs. From the project root, with src on PYTHONPATH:

```powershell
python -m pesisresearch.movement_chains <rows.parquet> --out <dir> --seed 42 --min-support 5 --years 2023 2024 2025 2026
```

Outputs:

* `chains.csv`: year, method (sampled, next_owners), base (1, 2, 3, all), depth (0…4, 5+, all), eligible, known, correct, wrong, unknown, coverage, correct_rate, wrong_rate, accuracy (= correct/known), keys (lookup size).
* `exclusions.csv`: year, base, reason, n.
* `steps.csv`: year, status (tracked or break reason), rows, covered (rows whose key was in the lookup), halves.

The console prints the depth=`all` rows, exclusions by reason and the step table.
