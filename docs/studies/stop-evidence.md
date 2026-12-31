# Winning-stop evidence and continuation bounds

This independent diagnostic uses the frozen #40 fixture contract and #27
rotation trace. It changes no forecasts. Private historical validation is pending.

## Synthetic Git Bash example

From the repository root in the project environment, create a temporary example.

~~~bash
work=$(mktemp -d)
PYTHONPATH=src:tests python -c 'from test_stop_evidence import fixture; import sys; d,f,e=fixture(); d.to_csv(sys.argv[1],index=False); f.to_csv(sys.argv[2],index=False); e.to_csv(sys.argv[3],index=False)' "$work/rows.csv" "$work/fixtures.csv" "$work/cert.csv"
PYTHONPATH=src python -m pesisresearch.stop_sensitivity "$work/rows.csv" "$work/fixtures.csv" "$work/report" --evidence "$work/cert.csv" --drop-game 2
~~~

Both sources have two games, one without a reply. Each has one 17 → 19 and
one 19 → 23 in one opportunity each, then two 23 → 23 links in three starts.
One repeated loaded play scores on departure. The last loaded start ends on
a scoring play. Only the observed final win has independent certification.
Its non-winning rate is 2/2. Model bounds are [2/3, 2/2]. The sharp difference
is [−1/3, 0]. Removing the empty fixture leaves the same point estimates.
These are synthetic checks only.

## Private mapping

Use the [#40 schema](reply-destinations.md) for complete fourth replies and the
explicit fixture manifest. Include all sources and all draws, including games
with no recorded reply. Observed uses stream and draw zero. Each model draw
must identify one stream and cover every game. Verify manifest completeness
and that no final rows are truncated against upstream records. Use public
model labels for source.

Remove verified_win from the rows after reviewing its provenance. Retain the
pre-play batting margin, slots, outs and end codes unchanged. Optional binary
target_reached records a simulator target proxy. This flag, a lead crossing,
winning_turn and terminal codes cannot independently certify a win.

The optional separate evidence CSV contains source, draw, game_id, period,
inning, turn, appearance and certificate. Supply at most one row per actual
final appearance. Invalid keys, nonfinal rows and duplicates fail validation.
Use win or nonwin only for independently verified results. For observed wins
require a matched winning event and period scoreboard. Use conflict when
independent records disagree. Use unknown or blank for unresolved evidence.
Omitted rows remain unknown and are also counted in missing. A source may
have no evidence at all. Never copy observed labels into simulations.
The caller must validate provenance. Omit --evidence to test absent evidence.

A possible win requires a final play starting tied or behind and ending ahead.
An impossible win certificate, impossible winning_turn or winning_turn paired
with certified nonwin is conflicting. A confirmed win can overlap a terminal
code. The flags count both. No code establishes a real out. Evidence counts
cover stops at the three requested origins only.

## Python API and output

Call stop_evidence.prepare(rows, fixtures, evidence) to get private anchors and
panel, then stop_sensitivity.summarize(anchors, panel). The CLI writes the three
returned aggregate frames to a fresh folder. Keep all private inputs and
intermediate frames local. To limit trace memory, prepare complete matched
fixture batches and concatenate both frames separately, checking all sources
and draw indices across batches. Never split a half.

* coverage.csv counts games, draws, game-draw pairs and zero replies.
* rates.csv reports counts per draw except game support. Compare full_rate
  first. Group s identifies 17 → 19, 19 → 23 or 23 → 23. For 23, entry splits
  the immediately preceding state into from19 and other (including absent).
  Departure uses runs on the origin. Do not sum overlapping all and split rows.
* differences.csv subtracts observed from model. Endpoints are model lower
  minus observed upper and model upper minus observed lower. This assumes
  assignments are unrestricted across sources and unresolved stops.

For #40 parity select full sensitivity, all streams, entry and departure all,
and one conflict policy. Compare origins, link, other, excluded and stop with
the same year and mode in #40 full totals. Link uses state_19 for origin 17
and state_23 otherwise. Other counts remaining live states. Eligible drops
quarantined anchors and counts excluded successors separately without skipping
forward. Excluded successors remain non-winning departures. The four counts
sum to origins. Stops partition into win, nonwin, unknown and conflict.
Conditioning on verified non-winners alone in #40 uses a different denominator.

## Sharp bounds and uncertainty

Both conflict policies retain full counts. The primary exclude policy drops
conflicting stops from restricted rates. The unresolved sensitivity treats
them like unknowns. Known wins leave the denominator. All live departures,
verified non-wins and unresolved stops incapable of winning are fixed.
Only unresolved possible wins are optional. The independent evidence status
of an impossible unknown stays unknown even though it cannot win under the
margin rule.

With H links, F fixed and U optional, the lower rate is H/(F+U) and the upper
is H/F for F positive. Assigning every optional stop to non-win or win attains
these limits. If F is zero but U positive, all defined assignments yield zero.
The all-win assignment is undefined. With no possible non-winning denominator
both limits are blank. The arithmetic assumes reliable margins and no hidden
constraints linking ambiguous stops. Reassess if scoreboard data disagree.

Reports cover seasons, pooled all, available 2024–26 games and individual
streams when multiple exist. The single observed estimate is reused. Optional
--drop-game adds an excluded view removing that game symmetrically. Within
season, bootstrap fixtures jointly with all draws intact (--seed 270037,
--repeats 2000). Each endpoint has its own percentile limits and number of
defined replicates. Inspect coverage before interpretation. These intervals
measure sampling variability of each endpoint separately and do not give
simultaneous coverage for the identified set. No match or bankroll inference.
