# Competing destinations in fourth-inning replies

Question for #27 and #30 — where does the next play start when a two-out
reply fails to load the bases again, especially after scoring? Examine origins
17 (first alone), 19 (first and second) and 23 (loaded). No simulator or
default changes. All historical checks remain pending local review.

## Synthetic Git Bash example

Use the project environment at the repo root. This creates a temporary example
with two fixtures, one having no reply, and no private inputs.

~~~bash
work=$(mktemp -d)
PYTHONPATH=src:tests python -c 'from test_reply_destinations import example; import sys; d,f=example(); d.to_csv(sys.argv[1],index=False); f.to_csv(sys.argv[2],index=False)' "$work/rows.csv" "$work/fixtures.csv"
PYTHONPATH=src python -m pesisresearch.destination_comparison "$work/rows.csv" "$work/fixtures.csv" "$work/report" --drop-game 2
~~~

Both observed and one simulated draw contain five target origins in each mode.
17 → 19 and 19 → 23 occur once each. Of three loaded origins, two stay loaded
(one scoring departure) and one is a verified winning stop. The full-sample
loaded repeat rate is 2/3 and the known non-winning rate is 2/2. Removing the
empty fixture changes coverage but leaves point estimates unchanged.

## Input contract

Supply private CSVs with headers. Keep all intermediate frames private.

* fixtures has source (public model label or observed), draw, game_id, year
  and optional stream (default 0). List every fixture even without a reply.
  Observed has stream and draw 0 exactly once per game. Each model draw
  covers the entire same schedule. Use unique draw indices across streams
  within each model, for example 32 times stream plus within-stream index.
  Assign a draw to the same stream across seasons. Missing entire draws or
  missing games across all sources require external manifest checks.
* rows uses those four keys, period (0 or 1), inning (3), turn (1),
  appearance (from 1), slot (1–12), runs, made, outs, s (8 times pre-play
  outs plus occupied-base mask), end and margin (batting-side period score
  difference immediately before the play). Optional skip follows #27.
  Include complete reply halves with winning turns, all states and excluded
  suffixes. Check final-play completeness upstream. Missing tails can look like
  stops. Games with no rows count as no recorded reply, without inferring why.
* Optional verified_win is 1 for an independently confirmed winning play,
  0 for an independently ruled-out win, blank without evidence. Only a final
  play crossing from nonpositive to positive margin can be confirmed. A
  contradictory positive flag, or a winning_turn code contradicted by margin
  or a negative flag, is conflict. Winning codes alone do not confirm wins.
  Continuing plays count as non-winning unless evidence conflicts. Other
  stops without verification are unknown. Check evidence coverage by source
  before using the restricted denominator.

Use a new private output folder. Omit --drop-game for the primary panel alone.
Supplying a game adds a separate excluded sensitivity removing that game from
every source and draw after manifest validation. Options --repeats and --seed
default to 2000 and 270037. For large inputs, process one model plus observed
at a time. To bound trace memory, call reply_destinations.prepare(rows, fixtures)
on complete matched game batches and concatenate the two returned frames
separately before aggregating. Validate coverage globally and keep the same
draw mapping. Never split a half. Apply any exclusions to both frames.

## Accounting and reconciliation

prepare returns private anchors and panel. reply_destinations.destinations
takes both and returns destinations.csv and coverage.csv frames. The CLI writes
both plus destination_comparison.compare output in comparisons.csv.

* Coverage counts game-draw pairs, with and without recorded replies.
* Read total and context levels separately. Context uses runs on departure
  (run_band 2 pools 2+), exact margin, left including current and unused
  jokers after skips, and whether the current batter is a joker. Only occupied
  context cells are emitted. Totals retain empty origins. Count sums equal
  origins within each cell. The denominator repeats on each destination row.
  Annual and all-year rates divide pooled counts. Blank means undefined.
* Raw keeps all records. Eligible removes quarantined origins and classifies
  a quarantined immediate successor as excluded. A live state gives exact
  next_mask and next_outs. Stops have no successor within the same source,
  draw, fixture, period, inning and turn. Stop priority is confirmed winning,
  terminal code (three_outs or too_many_outs), trace exhaustion, unresolved.
  Map archive codes explicitly before use. The terminal_code_only category
  can overlap exhaustion. Flags retain those overlaps. out_threshold records
  outs plus made reaching three, including modeled values. Neither a code
  nor this threshold proves a real out. No identities or sends are inferred.
* In full rows confirmed, nonwinning, unknown and conflict partition counts.
  The nonwinning sample omits the other three groups. Compare full and
  restricted rates with unknown counts visible. Never classify an unverified
  winning code as a known loss.
* For #39, use full annual totals in the same mode. Sum all predecessor
  groups in #39. Compare its 19 and 23 first_link counts with state_23
  destinations from those origins. Sum stop reasons for first_stop, use
  excluded for first_excluded and other live states for first_other. Restrict
  context to positive run_band for scoring departures. The upstream 17 →
  19 count matches #39 from17 anchors with a valid predecessor. These
  marginal counts cannot recover joint chains.

## Paired comparisons

For each origin and runs group (all, 0, 1, 2+, scoring), compare a model to
observed once. These groups overlap. Model counts and support losses are
per draw. Stream rows give point estimates if multiple streams exist.
Read pooled and annual rows separately. Delta is model minus observed in
probability units. Here raw means unstandardized within the selected mode.

Standardization matches on season and all four context fields above. Within
each shared cell use the observed count as weight for both destination
distributions. Report discarded opportunities on each side as observed_lost
and model_lost. Zero shared support gives blank standardized rates. Absent
destination categories have count zero in supported cells.

For all-stream intervals, resample fixtures with replacement within season.
Use identical fixture multiplicities for observed and every model draw, refit
shared support and observed weights each replicate, then report paired
percentile limits and valid replicate counts. Empty replicates are omitted,
so check valid counts and support before interpretation. No intervals are
computed for individual streams. Check annual and stream signs, especially
2023 separately, and the fixture 106563 sensitivity. These exploratory
comparisons cannot establish a tactical mechanism or forecast gain.
