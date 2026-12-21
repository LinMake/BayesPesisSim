# Runner assignment legality audit

`pesisresearch.movement_checks` checks joint runner assignments before any model is fitted.
It is independent of the extraction, fitting and lookup branches and imports none of them,
so it can catch errors in each. The engine is unchanged.

## Row contract

A row is `(s, item, src1, src2, src3)` with the shared encoding: `s = 8 * outs + mask`
(first=1, second=2, third=4), `item = 25 * runs + t`, `t = 24` ends the half, otherwise `t` is
the next state. Source codes per destination base: 0 empty, 1–3 pre-play base, 4 batter,
-1 unresolved.

`validate_assignment(s, item, sources) -> tuple[str, ...]` returns the reason codes in the
fixed order below. An empty tuple means a complete, legal row. `("unresolved",)` alone means the
row is consistent and at least one completion of its -1 entries is legal. Any other code means
the row is impossible as recorded.

| Code | Meaning |
| --- | --- |
| `state_out_of_range` | `s` is not an integer in 0–23 |
| `item_out_of_range` | `item` is not an integer in 0–124 |
| `source_out_of_range` | a source is not an integer in -1–4 (NaN, 260, `True`, strings) |
| `outs_decrease` | non-terminal next state has fewer outs than the start |
| `terminal_not_cleared` | `t = 24` with any nonzero source |
| `destination_mismatch` | a source is nonzero on an empty destination base or 0 on an occupied one |
| `origin_empty` | a source 1–3 names a base that was empty before the play |
| `duplicate_source` | the same resolved source fills two bases |
| `backward_move` | a runner ends on a lower base than it started |
| `passing` | a surviving participant ends ahead of one who started ahead of it (batter is behind every runner) |
| `too_many_participants` | runs + occupied destinations exceed runners + batter |
| `no_legal_completion` | the row has -1 entries and no fill with 1–4 is legal |
| `unresolved` | the row has at least one -1 entry |

Bounds are checked on the raw values. If any bound fails, only bound codes are returned
because the row cannot be decoded. `pack_sources(frame)` raises `ValueError` on any illegal
value before it casts to int8, so 260 can never wrap to a legal 4.

Assumptions. A participant who disappears without scoring may be out or wounded, so the number
of disappearances is not compared with the outs added. Staying on a base is allowed. Runs only
enter the participant bound: which participant scored is not identified, so scoring by the
batter past a surviving runner is not rejected. Unresolved entries are never filled in; the
completion search only decides whether a legal identity exists.

## Examples

| s | item | sources | result |
| --- | --- | --- | --- |
| 3 | 13 | 4, 0, 2 | `()` |
| 3 | 13 | 4, 0, 1 | `()` second leaves without being passed, first goes to third |
| 3 | 13 | 4, 0, 4 | `("duplicate_source",)` |
| 3 | 13 | 4, 0, 3 | `("origin_empty",)` |
| 3 | 13 | 2, 0, 1 | `("backward_move", "passing")` |
| 3 | 13 | 4, 0, -1 | `("unresolved",)` |
| 1 | 3 | -1, 4, 0 | `("no_legal_completion", "unresolved")` |
| 1 | 1 | 4, 0, 0 | `()` runner leaves without an out (wound) |
| 4 | 26 | 4, 0, 0 | `()` third scores |
| 17 | 24 | 1, 0, 0 | `("terminal_not_cleared",)` |
| 0 | 1 | 260, 0, 0 | `("source_out_of_range",)` |

## Frame audit

`row_reasons(frame)` returns a Series of reason tuples aligned with `frame.index`.
`audit(frame)` returns a dict:

```json
{
  "rows": 6,
  "affected_rows": 4,
  "impossible_rows": 3,
  "unresolved_only_rows": 1,
  "reasons": {"state_out_of_range": 1, "...": 0, "passing": 1, "unresolved": 2},
  "valid_impossible_rows": 1,
  "valid_unresolved_rows": 1
}
```

`reasons` always lists every code in the order above. Its counts overlap: a row with two codes
adds to both, while `affected_rows` counts each row once. `impossible_rows` counts rows with
any code except `unresolved`; `unresolved_only_rows` counts rows whose only problem is -1.
The `valid_*` keys appear only when the frame has a `valid` column and count rows marked valid
that are impossible or unresolved. The summary depends only on the multiset of rows, so sorting
or reindexing cannot change it.

## Tests

`tests/test_runner_legality.py` compares the checker with an independent oracle on every zero-run
transition: all 8 start masks, 8 destination masks, every start and added out count up to two
and all 125 tuples in {0..4}^3. The oracle keeps ordered subsets of the participants (runners
from the highest base down, then the batter), places them on the occupied destination bases
from the highest down and discards backward moves. It also covers scoring, wound, terminal,
unresolved and bound cases, the bundled JSON fixture and order invariance of the audit.

## Private-data validation

Run from the project root on the training frame written by the extraction branch:

```powershell
python -m pesisresearch.movement_checks <training-frame.parquet> --examples 20
```

The frame needs `s`, `item`, `src1`, `src2`, `src3` and optionally `valid`; appearance keys are
kept in the printed examples. The command prints the JSON summary above and then up to 20
affected rows with a `reasons` column. It writes no files. Historical results are pending.
