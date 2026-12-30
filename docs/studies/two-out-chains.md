# Consecutive two-out plays in fourth-inning replies

This diagnostic follows the same sequence of appearances through two transitions.
It uses archived observations and simulations. TrackRun2 and the launchers stay
unchanged. Historical validation is pending local review.

## Synthetic example

From Git Bash at the repository root with the project environment active, use a
fresh temporary directory. The fixture comes from the test suite.

~~~bash
work=$(mktemp -d)
PYTHONPATH=src:tests python -c "import sys; from test_two_out_chains import panel; panel().to_csv(sys.stdout, index=False)" > "$work/rows.csv"
PYTHONPATH=src python -m pesisresearch.two_out_chains "$work/rows.csv" > "$work/chains.csv"
~~~

The observed fixture and one identical model draw each have states
0, 8, 17, 19, 23, 23, 23. The three loaded appearances score 1, 0 and 1
runs. The final appearance wins. Both raw and eligible totals agree.

| Anchor | Entry | Anchors | Links to 23 | Scoring links | Stops |
|---|---|---:|---:|---:|---:|
| 19 | from17 | 1 | 1 | 0 | 0 |
| 23 | from19 | 1 | 1 | 1 | 0 |
| 23 | from23 | 2 | 1 | 0 | 1 |

The single 19 anchor completes 19 → 23 → 23 and scores on its first loaded play.
The all-23 view has two links in three opportunities. Overlapping anchors measure
different questions. Do not add the two views together or treat them as independent.

## Input and support

Call pesisresearch.two_out_chains.summarize(rows, fixtures=None, stratify=False)
with pandas frames. The CLI accepts the appearance CSV and optional
--fixtures and --stratify. Keep inputs private. The CLI writes aggregates to stdout.
Use public model labels for source.

Supply complete fourth replies, including winning turns and excluded suffixes.
Required columns are source, draw, year, game_id, period (0–1), inning (3),
turn (1), appearance (consecutive from 1), slot (1–12), runs, made (outs made),
outs (pre-play), s (8 times outs plus mask), end and margin (batting-side
period score difference before this appearance). Optional skip is an observed
skip distance. Other halves can establish fixture coverage but cannot enter a
chain. Check completeness against upstream manifests. Interior gaps and
duplicates fail validation, but a missing final play can look like a stop.

Use observed once at draw 0. Give each source a common draw index across all
games and seasons. For example combine stream and within-stream draw into
32 times stream plus draw. Supply one manifest row per source, draw, year and
game_id combination, including games with zero appearance rows. Without a
manifest the program infers coverage from input rows before selecting replies.
Each draw must cover the same fixtures. Confirm completely missing draws,
games and zero-appearance replies upstream. Absence cannot identify a tactical
skip. Retain the local fixture 106563 sensitivity separately.

## Reading the report

* Each annual and pooled (all) row describes one source, mode, state and
  predecessor group. Raw retains the full sequence. Eligible removes anchors
  quarantined by #27 trace and records an excluded immediate successor without
  jumping past it. This includes successors after rotation exhaustion.
* State 19 means first and second occupied with two outs. Entry from17 means
  first alone with two outs immediately before it. Other known predecessors
  are other. No previous row means unknown. State 23 means loaded with two
  outs and splits by from19, from23 and other_unknown. No runner identity,
  send decision or actual third out is inferred.
* Each anchor partitions into first_stop (no successor), first_excluded,
  first_other or first_link (successor is 23). End codes alone never decide
  these counts. For 19 only, first_link partitions again into the corresponding
  repeat categories. Each step stays within source, draw, fixture, period,
  inning and turn.
* origin_scored counts scoring anchors. first_scored and repeat_scored count
  scoring appearances at linked destinations. The corresponding runs columns
  sum runs. first_scoring_link and repeat_scoring_link count links where the
  departing play scores. Subtract from links to recover scoreless links.
* Link rates divide by anchors then first links respectively. chain_rate
  divides repeat links by anchors. Scored rates use the number reaching that
  position. Scoring-link rates condition on scoring at the departure.
  Undefined rates and inapplicable repeat fields stay blank.
* Counts pool draws. Per-draw means include zero-opportunity draws. Rates
  divide pooled counts. Support includes fixture and draw totals plus distinct
  games and draws with anchors. With --stratify, cells use the anchor's exact
  margin and left (remaining eligible slots including unused jokers and current
  batter after skips). Empty cells have zero counts. Inspect support before
  comparing conditional rates.

## Reconciliation with the local single-link study

Match fixtures, draw mapping, rotation exclusions and season first. Sum entry
groups within each state. For 19 compare first_link to local 19 → 23 arrivals.
For 23 compare first_link to all 23 → 23 links. Compare scoring and scoreless
departures separately. Use per-draw means for simulated totals and count
observed once. Before stratification, 19 first links must equal 23 from19
anchors. Each 19 repeat category must equal its 23 from19 first category.
These identities need aggregation across margin and left because the anchor
moves forward. Compare excluded successors separately from winners and other
final appearances. Resolve any mismatch in private state or ending mappings
before interpreting results. Reused seasons remain exploratory.
