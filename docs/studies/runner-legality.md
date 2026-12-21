# Runner assignment legality audit

`pesisresearch.movement_checks` checks joint runner assignments before any model is fitted.
It is independent of the extraction, fitting and lookup branches and imports none of them,
so it can catch errors in each. The engine is unchanged.

## Row contract

A row is `(s, item, src1, src2, src3)` with the shared encoding: `s = 8 * outs + mask`
(first=1, second=2, third=4), `item = 25 * runs + t`, `t = 24` ends the half, otherwise `t` is
the next state. Source codes per destination base: 0 empty, 1–3 pre-play base, 4 batter,
-1 unresolved.

```python
validate_assignment(s, item, sources, kunnari=0, technical=False) -> tuple[str, ...]
```

`kunnari` is the number of verified batter kunnari runs in the appearance (0 or 1) and
`technical` marks an appearance with a technical out ("Tekninen palo"), both as defined by the
shared evidence contract that #1 exports. The function returns reason codes in the fixed order
below. An empty tuple means a complete, legal row. Codes fall into three groups:

- `IMPOSSIBLE`: the row cannot happen as recorded, even allowing the supplied evidence.
- `EXCEPTIONS`: the row is legal only with evidence that is absent, contradicted or needs
  review. Reported separately, never counted as impossible.
- `unresolved`: the row has -1 entries. Alone it means some completion is legal.

| Code | Group | Meaning |
| --- | --- | --- |
| `state_out_of_range` | impossible | `s` is not an integer in 0–23 |
| `item_out_of_range` | impossible | `item` is not an integer in 0–124 |
| `source_out_of_range` | impossible | a source is not an integer in -1–4 (NaN, 260, `True`, strings) |
| `evidence_out_of_range` | impossible | `kunnari` is not 0 or 1, or `technical` is not a boolean or 0/1 |
| `outs_decrease` | impossible | non-terminal next state has fewer outs than the start |
| `terminal_not_cleared` | impossible | `t = 24` with any nonzero source |
| `destination_mismatch` | impossible | a source is nonzero on an empty destination base or 0 on an occupied one |
| `origin_empty` | impossible | a source 1–3 names a base that was empty before the play |
| `duplicate_source` | impossible | the same resolved source fills two bases |
| `backward_move` | impossible | a runner ends on a lower base than it started |
| `passing` | impossible | a surviving participant ends ahead of one who started ahead of it (batter is behind every runner) |
| `excess_runs` | impossible | runs + occupied destinations exceed the participants even with any kunnari the row could carry |
| `excess_outs` | impossible | runs fit, but runs + occupied destinations + added outs exceed the participants (plus any possible kunnari), and `technical` is False |
| `no_legal_completion` | impossible | the row has -1 entries and no fill with 1–4 is legal or an exception |
| `kunnari_inconsistent` | exception | `kunnari = 1` on a row that cannot carry it: terminal, no run credited, or batter not on third |
| `needs_evidence` | exception | legal with a verified kunnari but `kunnari = 0` (absent evidence) |
| `technical_review` | exception | fails out accounting with `technical = True`: flagged for review, not proved impossible |
| `unresolved` | — | the row has at least one -1 entry |

Bounds are checked on the raw values. If any bound fails, only bound codes are returned
because the row cannot be decoded. `pack_sources(frame)` raises `ValueError` on any illegal
value before it casts to int8, so 260 can never wrap to a legal 4.

### Accounting

For non-terminal rows, with `participants = 1 + popcount(mask)`, `occupied = popcount(t & 7)`,
`added = t // 8 - s // 8` and `k` the supplied kunnari:

    occupied + runs + added <= participants + k

Each survivor, run and added out needs its own participant. A verified kunnari batter both
scores and survives on third, so it adds one. This is the shared rule of #1, #3 and #4; the
departure bound `participants - occupied >= runs - k` follows from it. `k` counts only when the
row can carry it: at least one run and source 4 (or -1) on third. Otherwise the supplied value is
reported as `kunnari_inconsistent` and the row is checked with `k = 0`. With `e = 1` when the row
could carry a kunnari, else 0:

- the inequality holds with `k`: legal;
- `occupied + runs > participants + e`: `excess_runs` (no evidence can help);
- runs fit with `e` but outs do not: `excess_outs`, or `technical_review` with `technical`
  (plus `needs_evidence` when the runs also need the missing kunnari);
- the inequality holds with `e = 1` but not with `k = 0`: `needs_evidence`.

Terminal rows (`t = 24`) keep their rules: every base cleared and `runs <= participants`
(`excess_runs`). A kunnari can never be terminal. Evidence never waives source ordering,
uniqueness, occupancy, origin or terminal checks. A participant who disappears without scoring
may be out or wounded, so departures bound the added outs from above but need not equal them.
Staying on a base is allowed. Which participant scored is not identified, so scoring by the
batter past a surviving runner is not rejected.

Unresolved entries are never filled in. The completion search tries every fill with 1–4: if one
is legal only `unresolved` is returned; otherwise the exception codes of fills free of impossible
codes are returned with `unresolved`; with none, `no_legal_completion`. With `kunnari = 1` an
unresolved third must complete to the batter.

### Code changes since 895911a

| Before | Now |
| --- | --- |
| `too_many_participants` | `excess_runs` when no evidence could make the row legal; `needs_evidence` (kunnari 0) or `()` (kunnari 1) when a verified kunnari does. Terminal rows: `excess_runs`. |
| — | `excess_outs` / `technical_review`: added outs now enter non-terminal accounting |
| — | `evidence_out_of_range`, `kunnari_inconsistent` |

All other codes keep their meaning. `unresolved_only_rows` now counts rows whose only code is
`unresolved` (previously: unresolved and not impossible).

## Examples

| s | item | sources | kunnari | technical | result |
| --- | --- | --- | --- | --- | --- |
| 3 | 13 | 4, 0, 2 | 0 | False | `()` |
| 3 | 13 | 4, 0, 4 | 0 | False | `("duplicate_source",)` |
| 3 | 13 | 4, 0, 3 | 0 | False | `("origin_empty",)` |
| 3 | 13 | 2, 0, 1 | 0 | False | `("backward_move", "passing")` |
| 3 | 13 | 4, 0, -1 | 0 | False | `("unresolved",)` |
| 1 | 3 | -1, 4, 0 | 0 | False | `("no_legal_completion", "unresolved")` |
| 1 | 1 | 4, 0, 0 | 0 | False | `()` runner leaves without an out (wound) |
| 0 | 29 | 0, 0, 4 | 1 | False | `()` empty-base kunnari, batter stays on third |
| 0 | 29 | 0, 0, 4 | 0 | False | `("needs_evidence",)` |
| 3 | 62 | 0, 0, 4 | 1 | False | `()` one runner scores, one is out, kunnari run |
| 1 | 54 | 0, 0, 4 | 1 | False | `()` runner from first scores alongside the kunnari |
| 0 | 54 | 0, 0, 4 | 1 | False | `("excess_runs",)` |
| 4 | 26 | 4, 0, 0 | 1 | False | `("kunnari_inconsistent",)` batter not on third |
| 0 | 9 | 4, 0, 0 | 0 | False | `("excess_outs",)` |
| 0 | 9 | 4, 0, 0 | 0 | True | `("technical_review",)` |
| 1 | 9 | 4, 0, 0 | 0 | False | `()` the runner from first is out |
| 17 | 24 | 1, 0, 0 | 0 | False | `("terminal_not_cleared",)` |
| 0 | 1 | 260, 0, 0 | 0 | False | `("source_out_of_range",)` |

## Frame audit

Required columns: `s`, `item`, `src1`, `src2`, `src3` (or the three named by `columns=` /
`--sources`). Optional columns, read when present:

| Column | Use | When the column or a value is missing |
| --- | --- | --- |
| `valid` | `valid_*` counts, `--accepted`, pre-filter split | no `valid_*` keys; `--accepted` and `--prefilter` require it |
| `kunnari` | passed to `validate_assignment` | 0 (no verified kunnari) |
| `technical` | passed to `validate_assignment` | False |
| `evidence` | splits accounting codes by `none`, `kunnari`, `unaligned` (absent evidence), `contradicted` | label `missing` for every row; an empty value is `none` |
| `marker` | pre-filter grouping, consistency check | label `missing` |
| `reason` | pre-filter grouping (#1 reason) | `--prefilter` requires it |

Without the evidence columns every verified kunnari row is reported as `needs_evidence`, never
as impossible.

`row_reasons(frame, columns=COLUMNS)` returns a Series of reason tuples aligned with
`frame.index`. `audit(frame, columns=COLUMNS)` returns:

```json
{
  "rows": 6,
  "affected_rows": 4,
  "impossible_rows": 1,
  "exception_rows": 3,
  "unresolved_only_rows": 0,
  "reasons": {"state_out_of_range": 0, "...": 0, "needs_evidence": 2, "unresolved": 0},
  "evidence_columns": ["kunnari", "technical", "evidence", "marker"],
  "evidence_conflicts": 0,
  "accounting_by_evidence": {
    "excess_runs": {"kunnari": 1},
    "excess_outs": {},
    "kunnari_inconsistent": {},
    "needs_evidence": {"contradicted": 1, "unaligned": 1},
    "technical_review": {"none": 1}
  },
  "valid_impossible_rows": 1,
  "valid_exception_rows": 3,
  "valid_unresolved_rows": 0
}
```

`reasons` always lists every code in the order above; counts overlap, while `affected_rows`
counts each row once. `impossible_rows` counts rows with any impossible code and
`exception_rows` rows with an exception code but no impossible one. `accounting_by_evidence`
splits each accounting code by the row's `evidence` label, so `needs_evidence` under `unaligned`
is absent evidence, under `contradicted` contradictory evidence and under `none` a kunnari-shaped
row with no marker at all. `evidence_conflicts` counts rows whose columns disagree with the
contract (`kunnari = 1` iff `evidence = "kunnari"`, `marker` iff `evidence != "none"`, label
outside the four values); it is `null` without an `evidence` column. The `valid_*` keys appear
only with a `valid` column. The summary depends only on the multiset of rows.

## Pre-filter audit

An accepted-only audit cannot see false exclusions. `prefilter(frame, columns=COLUMNS)` audits
every row of the #1 export, excluded ones included, and returns:

```json
{
  "rows": 12, "accepted": 6, "excluded": 6, "excluded_masked": 5,
  "accepted_audit": {"...": "audit() of the valid rows"},
  "excluded_verdicts": {"accept": 1, "feasible": 2, "needs_evidence": 1,
                        "technical_review": 1, "kunnari_inconsistent": 0, "impossible": 1},
  "potential_false_exclusions": 2,
  "excluded_groups": [
    {"reason": "runs_exceed_departures", "marker": "True", "evidence": "kunnari",
     "accept": 0, "feasible": 1, "needs_evidence": 0, "technical_review": 0,
     "kunnari_inconsistent": 0, "impossible": 1, "rows": 2, "potential_false_exclusions": 1}
  ]
}
```

What can be checked on an excluded row: #1 writes -1 to all three sources of an invalid row.
`unmask` restores 0 on the bases the item leaves empty (all bases for `t = 24`), so occupancy,
outs, terminal clearing and the run/out accounting are checked exactly; identities on occupied
bases stay -1 and only the existence of a legal completion is checked. Ordering, passing,
duplicates and origins of the recorded identities cannot be checked there. Each excluded row gets
one verdict, worst first: `impossible`, `kunnari_inconsistent`, `technical_review`,
`needs_evidence`, `feasible` (only `unresolved`: some completion is legal under the row's own
evidence) or `accept` (fully resolved and legal, possible only with unmasked sources).

A potential false exclusion is an excluded row with verdict `accept`, or with verdict `feasible`
while #1 excluded it for run or out accounting (`runs_exceed_departures`,
`outs_exceed_departures`, `kunnari_unverified`, `kunnari_contradicted`, `technical_out`). Those
reasons depend only on `s`, `item` and the evidence, which survive the masking, so a disagreement
there is a real disagreement between #1 and this checker. A `feasible` row excluded for an
identity reason (`unknown_runner`, `backward`, `passing`, ...) is not flagged, because its
identities are not visible. Expected agreement: `kunnari_unverified` and `kunnari_contradicted`
rows land in `needs_evidence`, `technical_out` rows in `technical_review`, and the remaining
`runs_exceed_departures` / `outs_exceed_departures` rows in `impossible`. If a later export keeps
the pre-mask sources in other columns, pass them with `--sources` to check identities too.

## Tests

`tests/test_runner_legality.py` compares the checker with an independent oracle on every zero-run
transition: all 8 start masks, 8 destination masks, every start and added out count up to two
and all 125 tuples in {0..4}^3. The oracle keeps ordered subsets of the participants (runners
from the highest base down, then the batter), places them on the occupied destination bases
from the highest down, discards backward moves and requires one non-retained participant per
added out. The same enumeration with `technical=True` must give `()` exactly on the oracle's
legal tuples and `("technical_review",)` exactly on tuples that are legally placed but short of
participants for the outs. Evidence tests cover the verified kunnari (0, 29, [0, 0, 4]), the same
tuple without evidence and with contradicted evidence, (3, 62, [0, 0, 4]), a runner scoring
alongside a kunnari (1, 54, [0, 0, 4]), unsupported excess runs and outs, (0, 9, [4, 0, 0]) with
and without `technical`, the ordinary out (1, 9, [4, 0, 0]), terminal rows, evidence bounds,
missing columns and values, and the pre-filter verdicts and grouping. The earlier scoring, wound,
unresolved, bound, fixture and order-invariance tests are kept.

## Private-data validation

Use the #1 export from the head that writes `kunnari`, `marker`, `technical` and `evidence`
(`outputs/research/RunnerMovements_<stamp>/rows.csv`). From the project root:

```powershell
$env:PYTHONPATH = "src"
$rows = Join-Path (Get-ChildItem outputs/research -Directory -Filter "RunnerMovements_*" |
    Sort-Object Name | Select-Object -Last 1).FullName "rows.csv"
# Accepted rows only: expect impossible_rows 0, exception_rows 0, evidence_conflicts 0.
python -m pesisresearch.movement_checks $rows --accepted --examples 20
# Every row; excluded ones by #1 reason, marker and evidence. Examples are potential false exclusions.
python -m pesisresearch.movement_checks $rows --prefilter --examples 20
```

Without `--accepted` or `--prefilter` all rows are audited as given (the 895911a behaviour plus
the new keys); excluded rows then show `destination_mismatch` and `unresolved` because #1 writes
-1 to all their sources, empty bases included, so use `--prefilter` for them. The first
command prints the `audit` JSON and up to 20 rows with a `reasons` column; the second prints the
`prefilter` JSON and up to 20 potential false exclusions with `masked`, `verdict` and
`false_exclusion` columns. Nothing is written to disk. Historical results are pending.
