# Extract and audit runner movements from replay snapshots

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

## Implementation request

Implement movement_rows.py with build_rows(states, plays) returning a pandas frame following the shared contract. Follow matchups.examples, hitter.evidence and turns.HALF for the real columns. Join on HALF plus appearance, order by sequence within appearance and use the first before and last after snapshots including batter. Verify agreement with the state's mask, runs, destination and terminal convention. Exclude non-regulation and unsupported modes consistently with hitter.evidence. Keep invalid rows with an explicit reason and no usable label. Detect incomplete linkage, duplicate sequences, conflicting actors and substitutions. Do not equate an absent runner with a confirmed out or score.

Add a local-only export command reading MODEL/states.parquet and REPLAY/plays parquet partitions via existing config when invoked. Write a new snapshot with the rows, reason counts and coverage by year and base. Avoid loading private files on import.

Acceptance tests must construct synthetic raw frames using the repository column names and recover the attached example labels. Include shuffled multi-play appearances, identical appearance counters across halves, wounds, a scoring play with a newly occupied first, terminal bases, missing actors, duplicate ids and invalid destinations. Verify no cross-half joins and input-order invariance. Document any source fields that require later archive verification.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief and synthetic fixture, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.

## Shared contract

Paths below are relative to src/pesisresearch. Each branch is independently testable. Use the accompanying JSON as synthetic examples. Do not import an unmerged sibling module at module import time. Use dependency injection or deferred imports for integration.

One observation is a regulation appearance. State s = 8 * outs + occupancy bitmask (first=1, second=2, third=4). Accepted item = 25 * runs + t where t=24 ends the half and otherwise t is the next state. For each of three destination bases, the source code is 0 for empty, 1–3 for the corresponding pre-play base, 4 for the batter and -1 for unresolved. No player IDs in model keys. Terminal transitions clear all bases. Never duplicate a source, move a runner backwards, pass a surviving runner, invent an identity for an unknown source or condition on future play information. Source 4 is behind every original runner. Keep ambiguous or inconsistent evidence visible in audit counts.

The training frame has integer year, game_id, s, item, src1, src2, src3 and boolean valid. Keep appearance keys for traceability. The portable lookup is a dict keyed by (s, item) with values (sources, cdf), arrays of shapes (K,3) int8 and (K,) float64. Each row is a complete joint assignment. The CDF ends at 1.0. Missing keys mean use the existing conservative next_owners fallback. Synthetic JSON contains fixture rows, not claimed observations.

Fixture: `docs/tasks/runner-extract.json`. Related branches: research/runner-extract, research/runner-estimate, research/runner-simulate. Merge extraction and estimation before simulator integration.

## Implementation

`pesisresearch.movement_rows.build_rows(states, plays)` returns one row per regulation state row
(period < 2, games 76284 and 76412 excluded as in `hitter.evidence`), sorted by the appearance keys.
Plays join on `turns.HALF + ["appearance"]` only, so equal appearance counters in different halves
never mix. Within an appearance plays are ordered by `sequence`. The first play's before snapshot
and the batter (first non-missing, as in the state table) define the sources. The last play's after
snapshot defines the destinations. A player ID on a destination base is matched against the pre-play
bases (1–3) and the batter (4); an empty base is 0 and any other ID is -1. Terminal items (t = 24)
clear all bases and skip destination checks. Absent pre-play participants are counted in `absent`
but never classified as outs, scores or wounds.

Columns: `game_id, period, inning, turn, appearance, year, s, t, runs, item, src1, src2, src3,
valid, reason, kunnari, marker, technical, evidence, marker_base, marker_after, batter_base, skips,
normalized, plays, absent`. `reason` is `ok` for valid rows,
otherwise the first failing check in `REASONS`: duplicate_appearance, unlinked, duplicate_sequence
(a game/sequence pair repeated anywhere), broken_chain (a play's before snapshot differs from the
previous play's after snapshot), batter_conflict (several batters or a different state batter),
duplicate_id, missing_actors (base snapshot changed without actors), conflicting_actors
(non-numeric actors or an actor who was neither a pre-play runner nor the batter), mask_mismatch,
outs_mismatch, runs_mismatch, destination_mismatch, censored (`usable` false), unknown_runner
(substitution or unlinked ID), backward, passing, kunnari_contradicted, kunnari_unverified,
runs_exceed_departures, technical_out, outs_exceed_departures (see the accounting rule below).
Invalid rows carry -1 in all three sources. `absent` is missing for terminal and unlinked rows.

### Kunnari evidence and accounting (round 2, shared with #3 and #4)

A batter who hits a kunnari scores and stays on third. The audit columns carry the replay evidence;
they never enter the (s, item) key or change the source semantics.

- `marker` (bool): a `löi kunnarin!` action appears in the appearance.
- `technical` (bool): a `technical` action (replay kind `x`, "Tekninen palo") appears.
- `kunnari` (int8, 0 or 1): verified batter kunnari runs.
- `evidence`: `none` (no marker); `kunnari` (verified, `kunnari == 1`); `unaligned` (absent
  evidence: actions and actors do not align as in `hitter.actors`, or the batter id is missing);
  `contradicted` (a marker aligned to another actor, more than one marker, batter not on third
  (`src3 != 4`), no run credited, or a terminal row).

Alignment follows `hitter.actors`: drop `laiton`, `skip`, `technical` and empty names from
`actions`, then pair the remaining names with the comma-separated `actors` in order; a play aligns
only when the counts match and every actor is numeric. The batter is the state batter (the first
replay batter if the state has none). Verified means every marker aligns to that batter, the batter
is on third after the last play, runs >= 1, and the row is non-terminal. `evidence` and `kunnari`
are computed for every row from the resolved sources before invalid rows are blanked, so
`kunnari == 1` can appear on a row invalid for another reason; consumers use valid rows only.

Non-terminal rows: participants = 1 + popcount(s & 7), occupied = popcount(t & 7),
added outs = t // 8 - s // 8, departures = participants - occupied. A row is consistent iff
`occupied + runs + added_outs <= participants + kunnari` (outs_exceed_departures) and
`departures >= runs - kunnari` (runs_exceed_departures). Terminal rows are unchanged. Order of the
accounting reasons:

1. kunnari_contradicted: evidence `contradicted` and the row fails accounting.
2. kunnari_unverified: evidence `unaligned`, fails without the credit, passes with it.
3. runs_exceed_departures: runs exceed departures plus the verified kunnari.
4. technical_out: fails outs accounting and the appearance has a technical action. A review
   category, still invalid.
5. outs_exceed_departures: any other outs accounting failure.

All earlier checks (duplicate source, backward, passing, occupancy, origin occupancy, terminal
clearing, actors) are unchanged and never waived by evidence. `build_rows(states, plays,
credit=False)` reproduces the round-1 rows (no credit, no evidence reasons) for comparison.

Play-level marker evidence (round 3, audit only, never changes a verdict): `marker_base` (int8)
is the base (1–3) the last marker's aligned actor holds in the after snapshot of the marker play
itself, 0 off base, -1 without an aligned marker; `marker_after` counts later plays of the
appearance that change the bases or score; `batter_base` is the batter's base after the last play
(0 off base, -1 batter unknown). `kunnari_review(rows)` lists invalid marker rows with evidence
`contradicted` or `unaligned` and a `detail`: `unaligned`, `not_on_third` (the actor is not on
third after the marker play), `moved_after_marker` (on third after the marker play, then a later
movement play and the batter is not on third at the end), or `other` (more than one marker, no
run, terminal or another actor). These rows keep `kunnari_contradicted` and are never accepted
from play-level evidence; the s=3, item=56 archive case is the `moved_after_marker` pattern.

### Trailing skip normalization (round 3, shared with #6)

`trailing_skips(plays)` returns a boolean Series aligned to `plays.index`, True for a verified
trailing skip play; the rule is identical to `runner_outcomes.trailing_skips` (#6). Per
HALF + appearance in `sequence` order, `original` is the first non-null batter. The candidate
suffix runs from the first play with a non-null batter other than `original` to the end of the
group. It is marked only if every play in it has a later batter (not `original`, not null),
`actions` exactly `skip`, `actors` exactly that batter's id, `runs_added == outs_added == 0`,
`outs_after == outs_before` (when both exist), equal before and after bases (null-equal) and a
before snapshot equal to the previous play's after snapshot, and the group has a play of
`original` that is not a pure skip. All or nothing: a return of `original`, a live action of a
later batter (even before a pure skip), a state change, a wrong actor or an all-skip group marks
nothing and the row keeps its raw behaviour.

`build_rows(..., normalize=True)` (default) drops the marked plays before aggregation and runs every
check on the remaining active plays; `duplicate_sequence` is still checked on all plays. The
appearance key is unchanged, the input frame is not modified, and the replay keeps the skips for
rotation consumers. `skips` (int8) counts trimmed plays and `normalized` is `skips > 0`.
`normalize=False` reproduces 7c8214c (`skips == 0` everywhere). `recoveries(raw, rows)` counts
rows whose reason changed or that were normalized by `year, before, after, recovered, marker,
evidence, normalized`.

### batter_conflict diagnostics

`pesisresearch.batter_conflicts.batter_conflicts(rows, states, plays, changes=None, normalize=True)`
returns one row per batter_conflict or normalized row (`normalize` must match the rows). Only
verified trailing skips are trimmed; nothing else is recovered or reassigned. Columns: the
appearance keys, `year, s, t, runs, state_batter, first_batter, first_agrees, replay_batters,
plays, changed_plays, first_change` (1-based play position of the first non-null batter that
differs from the first; 0 if none), `change_sequence, missing_ids` (plays without a batter id),
`returns` (the first batter reappears after the change), indicators on the changed plays (`skip`,
`technical` (action or kind `x`), `announced`, `unannounced` (not announced, skip or technical),
`joker` (slot > 9), `issues` (replay issues on the play), `substitution` (a changes.csv lineup
change for the batting team after the first play and up to the last changed play)), `later_actor`
and `later_on_base` (a later batter id appears among the actors or the base snapshots),
`state_mismatch`, `category` and `other_reason` (the reason the row would get if batter_conflict
were not checked, taking the first batter; `ok` means mask, outs, runs, chain, actors and
accounting reconcile), `skips`, `normalized`, `reason` (the row's verdict) and `resolution`:
`conflict` (still batter_conflict, invalid), `recovered` (valid after trimming) or
`normalized_invalid` (trimmed, then rejected by a later check such as conflicting_actors).
Indicators describe every replay play, trimmed skips included, and are NA when their column is
not in the partitions.

`category` names the indicator shared by every changed play, not a proven cause: state_mismatch,
skip, technical, announced, mixed (every changed play has an indicator but not the same one), or
unknown. `summary(diag)` counts rows by year, replay_batters, category, resolution and
other_reason; `overlap(diag)` counts every combination of indicators with category and resolution.

Replay indicators not in the plays export: the `unannounced`, `lineup_unknown`, `joker_repeat`,
`order`, `carry` and `reopened` warnings (only in exceptions.csv, at most three per game and
reason), the third-hit `interrupted` rotation decision, and lineup changes (changes.csv, read
when present). Read from the export when a partition has them: `actions` (`skip`,
`technical`), `kind`, `announced`, `slot`, `issues`, `offense`. Replay does not advance `appearance` on a skip
("jätettiin välistä"), so a skipped batter's play joins the previous appearance.

### Private-data command

From the project root with the configured outputs (PowerShell):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m pesisresearch.movement_rows
$run = (Get-ChildItem outputs/research -Directory -Filter "RunnerMovements_*" |
    Sort-Object Name | Select-Object -Last 1).FullName
Get-Content "$run/report.md"
python -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1] + '/comparison.csv'); print(c.groupby(['marker', 'status', 'reason'])[['before', 'after']].sum().to_string())" $run
python -c "import pandas as pd, sys; r = pd.read_csv(sys.argv[1] + '/rows.csv'); m = r[r.marker]; print(pd.crosstab([m.evidence, m.reason], m.year, margins=True).to_string())" $run
python -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1] + '/batter_conflicts.csv'); print(d.first_agrees.value_counts()); print(pd.crosstab(d.year, d.replay_batters, margins=True)); print(pd.crosstab(d.category, d.other_reason, margins=True))" $run
```

Raw vs normalized (round 3). The same run builds both; `skip_*` files compare
`normalize=False` (before) with the export (after):

```powershell
python -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1] + '/skip_comparison.csv'); print(c.groupby(['marker', 'status'])[['before', 'after']].sum().to_string())" $run
python -c "import pandas as pd, sys; r = pd.read_csv(sys.argv[1] + '/skip_recoveries.csv'); print(r.groupby(['year', 'before', 'after', 'marker']).n.sum().to_string()); print(r[r.recovered].groupby(['year', 'marker']).n.sum().to_string())" $run
python -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1] + '/batter_conflicts.csv'); print(pd.crosstab([d.resolution, d.category], d.reason, margins=True).to_string())" $run
python -c "import pandas as pd, sys; k = pd.read_csv(sys.argv[1] + '/kunnari_review.csv'); print(k.groupby(['detail', 'reason', 's', 'item']).size().to_string())" $run
```

To reproduce the raw rows in isolation (no snapshot written):

```powershell
python -c "from bayespesissim.config import MODEL, REPLAY; import pandas as pd; from pesisresearch.movement_rows import build_rows, PLAYS; s = pd.read_parquet(MODEL / 'states.parquet'); p = pd.concat([pd.read_parquet(f) for f in sorted((REPLAY / 'plays').glob('202[1-6]*.parquet'))], ignore_index=True); raw, rows = build_rows(s, p, normalize=False), build_rows(s, p); print(raw.valid.sum(), rows.valid.sum(), rows.normalized.sum(), rows.skips.astype(int).sum())"
```

If `PESIS_OUTPUT` is set, replace `outputs` with that folder. The command reads
`MODEL/states.parquet`, the 2021–2026 `REPLAY/plays/*.parquet` partitions and, when present,
`REPLAY/changes.csv`, only when run, and writes `outputs/research/RunnerMovements_<stamp>/` with:

- `rows.csv`: columns above.
- `reasons.csv`: `year, reason, n`.
- `coverage.csv`: `year, base, occupied, valid, batter, runner, share` (non-terminal rows whose
  destination base is occupied, valid ones and their source kind).
- `comparison.csv`: `year, marker, status, reason, before, after, change` where before is
  `credit=False` and after is this export (both normalized, so only the kunnari credit differs);
  status is accepted or excluded.
- `transitions.csv`: `before, after, marker, evidence, n` (reason before and after per row).
- `skip_comparison.csv`, `skip_transitions.csv`: the same with before = `normalize=False` (7c8214c).
- `skip_recoveries.csv`: `year, before, after, recovered, marker, evidence, normalized, n`.
- `kunnari_review.csv`: appearance keys, `year, s, t, runs, item, reason, evidence, kunnari,
  marker_base, marker_after, batter_base, plays, skips, detail`.
- `batter_conflicts.csv`: columns of `batter_conflicts` above.
- `batter_conflict_summary.csv`: `year, replay_batters, category, resolution, other_reason, n`.
- `batter_conflict_overlap.csv`: the indicator flags, `category, resolution, n`.
- `report.md` and `manifest.json`.

Historical results remain pending.

### Fields needing archive verification

Read by existing research code against the archive: HALF keys, `appearance`, `sequence`, `batter`,
the three before columns, `first_after`, `actors`, `runs_added`, `outs_added`, `outs_after` and, in
states.parquet, `year, s, t, runs, mask, usable, batter, period`. Only present in
`reconstruction.replay.FIELDS` and so unverified against the stored partitions: `second_after`,
`third_after`, `outs_before`. The command checks `outs_before` and `outs_after` only when a
partition contains them. states.parquet has no `valid` column. That flag comes from
`hitter.evidence`, and these rows define their own. `half_before` and `half_after` are running half
scores, not half identifiers, and are unused. The participant check assumes `actors` lists the
moving runner or batter of each event, as `replay` writes it.
