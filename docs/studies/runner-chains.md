# Runner identity across a half-inning

`pesisresearch.movement_chains` feeds runner identity estimates forward until the end of each half. #3 (`movement_model`) scores one appearance at a time, starting from the correct pre-play identities. Here every estimate starts from its own previous estimates. Historical results are pending.

## Paths

Rows are the movement rows export (#1). They are read in the order game_id, period, inning, turn, appearance. Duplicate keys raise. Each batter is identified by an appearance token, the appearance number, which is unique within a half. Three paths run side by side, and all of them clear at every half boundary.

* **truth** applies the observed src1–src3 labels of valid rows. It is the only path that reads labels. With an audit (the CLI default, `movement_model.audit` from #3), a valid row the audit labels `malformed:<reason>` is censored as `audit:malformed:<reason>`, so rows disputed upstream need no manual filtering.
* **sampled** sees only the accepted (s, item) sequence and its own previous estimates. For a key in the lookup it draws one complete joint assignment by inverse CDF. If the key is missing it uses the conservative `conditional.next_owners` codes, so a missing key gives the same result as in #2. The source code -1 marks an unknown runner.
* **next_owners** is conservative tracking throughout.

The random generator for each half is `SeedSequence([seed, game_id, period, inning, turn])`. One uniform is drawn per appearance, whether or not it is used. The estimates therefore do not depend on which other games are present, on the row order of the file, or on any label. A malformed lookup assignment raises.

Only the contract columns (keys, year, s, item, src1–src3, valid) plus optional `reason` are kept for tracking. #1's audit columns `kunnari`, `marker`, `technical` and `evidence` are tolerated and dropped before either path runs. Only the audit callable sees them, and its label reaches the truth path alone. `fit_lookup` receives the full export, because #3 vets each training row with its own evidence. The lookup key stays (s, item).

### Kunnari

A verified kunnari is s=0, item=29 (one run, third occupied) with sources [0, 0, 4]: the batter scores and stays on third. The tracker needs no special case. The batter's token sits on third and takes part in later plays like any runner. The synthetic chain in `tests/test_runner_chains.py` covers it: the kunnari, a single on which he holds third, and a play on which he scores from third. With the key in the lookup the sampled path keeps his identity at depth 0 and 1. With the key missing, the fallback abstains (next_owners abstains on every scoring item), and the abstention is carried to the next play even though that key is covered and the truth is known. The truth path never repairs an estimate.

### Quarantined rows

A quarantined technical or multi-out row (valid=False) censors truth on all its occupied destinations, and that unknown truth follows the runners until they leave. Its labels are never read. If the row is dropped from the export instead, the appearance gap censors the rest of the half on every path.

## Scoring

After each tracked transition, every occupied destination base with traceable truth produces one record. The sampled and next_owners predictions are each **known** or **unknown**, and a known prediction is either **correct** or **confidently wrong**. The denominator is `eligible`, all traceable destinations. Truth that is unknown is never scored. An unknown prediction is never correct. Results are reported by year, method, destination base and chain depth, with `all` margins. `known` is the number identified. `covered` counts eligible records whose key was in the lookup, and `uncovered_unknown` counts unknown predictions on rows the lookup did not cover (fallback abstentions). Depth counts appearances since the true runner batted: 0 means the batter reached on this play, and `5+` pools longer chains.

## Censoring and resets

* **Invalid label.** If the row is invalid, or its labels contradict (s, item), the truth for its occupied destinations becomes unknown. The reason is kept (`invalid:<reason>` or `malformed:<reason>`). A valid -1 label gives `unresolved`. Later valid rows carry this unknown truth along with the runner, so only that runner is censored, until he scores, is out or the half ends. A batter who reaches later is traceable again. The estimate paths continue, because the accepted sequence is intact.
* **Broken sequence.** Several events break the sequence: an appearance number gap (`gap`), a state that differs from the previous item's t (`discontinuity`), a first row with s ≠ 0 (`start`), a row after t=24 (`after_terminal`) and a missing or out-of-range state (`bad_state`). Each one excludes the rest of the half on every path. **The documented reset is the next half.**
* Each exclusion is reported per occupied destination base, with base 0 when no usable item exists. Exclusions are not in any denominator.

## Why conditioning on accepted items is diagnostic only

Both estimate paths are given the historical item sequence. In simulation the item is drawn by the engine, and with matchups the identity estimate changes the acceptance of later items (`advance_accept`). That feedback is missing here. Item errors and identity errors cannot compound, and every half has its real length and its real number of runners. The result measures identity drift under perfect transitions. It is not a forecast of simulated accuracy and not a validation of the simulator. It must not be used to choose the lookup, min_support or the seed on the 2023–26 folds. Lookups are fit strictly before each year, but the evaluation still uses within-year observed states, and those folds have been inspected repeatedly.

## Before/after comparison

`compare(before, after)` takes the records of two exports, for example before and after the #1 extraction fixes. A unit is an occupied destination (appearance keys + base) with traceable truth. Units in both exports are **common**. `before_only` units lost eligibility and `after_only` units gained it. The outcome counts `before_*` and `after_*` (correct, wrong, unknown) are taken on common units only, so their difference is an accuracy change on the fixed denominator `common`. Eligibility changes show up only in `before_eligible`, `after_eligible`, `before_only` and `after_only`. `truth_changed` counts common units whose true runner differs between exports. Depth is the after depth (the before depth for `before_only`). Each export fits its own lookup from its own earlier years. Half seeds depend only on the half keys, so a common unit with the same state sequence gets the same draws.

## Private-data validation

Export #1's rows (for example `rows.parquet` from the RunnerMovements snapshot). #3's `movement_model` must be importable, because `fit_lookup` and `audit` are imported only when the command runs. Nothing needs to be filtered by hand: #1 marks its own invalid rows, and #3's audit censors the truth on rows it disputes. `--no-audit` turns the audit off. From the project root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
# Coverage and correctness by base and depth for one export
python -m pesisresearch.movement_chains rows.parquet --out out\chains --seed 42 --min-support 5 --years 2023 2024 2025 2026
# Before/after the extraction fixes, on common rows
python -m pesisresearch.movement_chains rows_after.parquet --before rows_before.parquet --out out\chains-compare --seed 42 --min-support 5 --years 2023 2024 2025 2026
```

Outputs:

* `chains.csv`: year, method (sampled, next_owners), base (1, 2, 3, all), depth (0…4, 5+, all), eligible, known, correct, wrong, covered, uncovered_unknown, unknown, coverage, correct_rate, wrong_rate, accuracy (= correct/known), keys (lookup size).
* `exclusions.csv`: year, base, reason, n.
* `steps.csv`: year, status (tracked or break reason), rows, covered (rows whose key was in the lookup), halves.
* With `--before`, the same three files for the earlier export prefixed `before_`, plus
  * `compare.csv`: year, method, base, depth, before_eligible, after_eligible, common, before_only, after_only, truth_changed, before_correct, before_wrong, before_unknown, after_correct, after_wrong, after_unknown.
  * `flows.csv`: year, method, before, after, n. Outcomes are correct, wrong, unknown or ineligible, one count per unit.

The console prints the depth=`all` rows, exclusions by reason, the step table and, with `--before`, the depth=`all` comparison. Historical rates are not test targets.
