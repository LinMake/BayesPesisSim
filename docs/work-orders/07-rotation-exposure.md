# [07/09] Trace where batting rotations lose opportunities

**GitHub-only implementation assignment.** Commit directly to `agent/07-rotation-exposure`. This is a draft with a work order only. Leave it open for historical validation.

**Owned files**
- `src/pesisresearch/rotation_exposure.py`
- `tests/test_rotation_exposure.py`
- `docs/work-orders/07-rotation-exposure.md`

## Objective and boundary

Explain how a simulator can reach three eligible batters too rarely yet reach one too often. This is diagnostic only. The published late-order study reports 5,540 observed vs 4,824 CleanClock turns at three remaining and 1,809 vs 2,692 at one. Use those as context only. Read order_clock.replay, late_order.history, late_report.diagnostics, conditional.turn and docs/studies/late-order.md. Do not edit the simulator. No fitting or year cutoff is needed for this audit.

## Required API

- trace(rows) -> DataFrame. Accept one row per (source, draw, A), all base states, with year, slot, runs, made, outs, s, end, and optional explicitly observed skip distance. source is observed or a model name. draw=0 for replay and distinct nonnegative IDs per simulation. Sort internally, validate contiguous appearances and restore key order. Reset for each source/draw/half. Never mix draws.
- Reconstruct current regular cursor, regular positions left, used joker mask, prior runs, gap, left before current batter after skips, and remaining capacity after the play. Follow the first-regular anchor, modulo-nine gaps, three single-use jokers and pair reset in order_clock.replay. Preserve joker usage across pairs. Distinguish third outs (outs+made>=3), winning_turn, exhaustion, pair extension, unresolved endings and continuation. A terminal code alone cannot prove a third out. Only use end on the final row of each half. Keep overlapping flags and an explicit precedence. Distinguish inferred skips from confirmed markers and unknown opening offsets. Flag contradictions and quarantine the affected suffix. No future rows in pre-turn counters.
- summarize(trace) -> (exposure, flows, exclusions). Include depths 1–12, zero support and blank rates, by source/year/inning. Report entered turns, distinct halves reaching a depth, first entries vs revisits, departures grouped by next depth or termination, jumps bypassing depth, pair resets, outs, scoring, joker-only states. Report raw counts and per-100-started-halves rates. Reconcile all entries and exits including censored boundaries. Keep draw weighting explicit. Supply a function comparing sources on matched fixture IDs, including omissions in inning four. Do not invent missing turns from aggregate CSVs.

## Acceptance examples

A clean [1..9,10,11,12] scoreless half yields left=12 down to 1, three joker-only turns and exhaustion. Slots [8,10,2] imply two skipped positions (9 and 1), including across a joker. With two runs on the last joker the next regular has nine positions, zero unused jokers. Test a simultaneous third out, repeated joker, occupied-base gap, inconsistent skip annotation, changed draw order, chase ending and one missing reply. Show an exact flow balance and a synthetic comparison attributing lost exposure to an earlier out vs a jump. Document which extra counters local integration needs.

## Working agreement for the GitHub-only implementer

This draft starts with a specification. Implement on **this PR's head branch** and push commits to it. Do not merge or open a replacement. Branches 01–09 start independently at the same main commit. No sibling imports or assumptions that another PR has landed. Use the specified API, inject synthetic upstream outputs, and include a runnable example in this file. Keep edits within the listed files. If a shared interface must change, explain the proposed change on this PR and pause only the affected part.

Read docs/studies/late-order.md and docs/studies/order-clock.md. Source under src/pesisresearch is authoritative for existing interfaces. No private inputs, config/local.yaml, trained snapshots, odds, network calls or machine-specific paths. Do not invent historical results, change production defaults, or commit generated outputs. Preserve the baseline RNG stream. Avoid import-time work. Use existing requirements, Python 3.10, pathlib, NumPy/pandas/SciPy and unittest. No global pandas or RNG settings. Keep the public functions documented, deterministic and free of input mutation.

### Shared contract for this series

Implement only fields relevant to this task. These are **new adapter contracts**, not claims that one file already contains all fields. A is the ordered appearance key (game_id, period, inning, turn, appearance). D is A plus origin. IDs are positive integers or explicitly missing. year is the match season. Regulation period 0–1, inning 0–3, appearance starts at 1 per half, batting slot 1–12, outs 0–2, s = 8*outs + mask. Begin with a lone runner on third (origin=3, mask=4). left counts eligible batters including the current batter after skips, 1–12. prior counts runs in this half strictly before the appearance. Pre-turn ID fields are batter, runner, pitcher and opp (defending team). Never confuse slot with player ID. Restrict estimates to past seasons, use projected identities and simulated state at inference. Missing identities back off explicitly. No use of eventual outcomes, runs on this turn, ending labels, final lineup changes or prices as predictors.

For supervised fits filter year < cutoff_year before learning any vocabulary, normalization, support or priors. Do not mutate, reorder or expand queries. Never use a DataFrame index as an event key. Reject duplicate training D and inconsistent encodings. Predict on unlabeled queries. Show that appending contradictory future labels to history cannot change earlier estimates. Fit and predict inactive paths must preserve supplied baseline values exactly. Distinguish invalid inputs from valid sparse fallbacks. Report sample and exclusion counts. Include tiny constructed positive, negative, sparse and malformed cases. No dependency on an unavailable integration run.

### Handoff

- [ ] Commit implementation, focused synthetic tests and a usage example. Run the focused tests and python -m unittest discover -s tests with src on PYTHONPATH. Report exact commands, versions and pass/fail/skip counts. If blocked by dependencies, state the precise failure.
- [ ] Post a PR comment with changed files, public signatures, example input/output, edge cases, unresolved assumptions and the exact local integration hook. Keep this PR open for review. No claims of model improvement from synthetic fixtures.
- [ ] Maintainer owns private replay mapping, simulator wiring, byte-for-byte inactive parity, rolling 2023–26 Miesten Superpesis evaluation, independent streams, structural checks, date-paired log loss/Brier plus AUC, ECE and accuracy, and the 2025–26 bankroll grid. Each feature will be switched on separately. No historical run required from this agent.

Focused command with src on PYTHONPATH

```text
python -m unittest discover -s tests -p test_rotation_exposure.py
```

## Implementation notes

`src/pesisresearch/rotation_exposure.py` provides `trace(rows)`, `summarize(trace)` and `compare(trace, reference="observed", by=("inning",))`. It is diagnostic only, reads no files and does not import sibling work orders or the simulator.

- **Input.** One row per `(source, draw, game_id, period, inning, turn, appearance)` with `year, slot, runs, made, outs, s, end` and optional `skip` (explicitly observed skip distance before this batter, missing when not observed; NaN, `None` and `pd.NA` in nullable `Int64`/`Float64`/object columns all mean not observed, so an opening regular stays `unknown_offset` and a later gap stays `inferred`). Malformed inputs raise `ValueError`: missing columns, non-integral or out-of-range values, `s // 8 != outs`, observed draws other than 0, duplicate keys, appearances not contiguous from 1, or a year that changes within a half.
- **Clock.** Follows `order_clock.replay`: the first regular anchors the order (its offset is `unknown_offset`), later regular gaps are `(slot - 1 - cursor) % 9`, three single-use jokers, and a reset to nine regular positions once per transition crossing an even run total, with the same cursor and joker mask. `left` = regular positions including the current regular after skips, plus unused jokers including the current joker. `capacity` is the number eligible after the play and any reset. Pre-turn fields (`cursor, regular, used, unused, prior, gap, skipped, left, joker_only`) never read later rows; `next_left` and `ending` are outcome labels.
- **Endings.** Flags overlap: `third_out` (outs + made >= 3), `winning_turn` (final row with that code), `exhaustion` (capacity 0), `pair_extension` (a reset at zero capacity), `unresolved` (final row with none of these), `continued`. `ending` applies the precedence third_out > winning_turn > exhaustion > unresolved > quarantined successor > continue. `end` is read only on the final row of a half; a `three_outs` code without three outs is noted as `code_without_third`, and a `rotation_candidate` code without exhaustion as `candidate_not_exhausted`.
- **Contradictions.** `after_third`, `after_exhaustion`, `outs` (pre-turn outs differ from the previous row's outs + made), `overrun`, `repeat_joker`, `skip_conflict` (an explicit skip that disagrees with the inferred gap, or a nonzero skip on a joker). The first contradiction and the rest of its half are quarantined. Skip status is `none`, `inferred`, `confirmed`, `conflict` or `unknown_offset`. Occupied-base gaps are flagged, not quarantined.
- **Summary.** `exposure` covers depths 1-12 for every source/year/inning present, with raw counts summed over draws, `draws`, `weight = 1/draws`, `started` halves, `*_per100` rates per 100 started halves and blank (NaN) conditional rates without support. `flows` lists every transition (`from_depth` 13 is a half start, `to_depth` 0 a termination; kinds `start, step, jump, reset, third_out, winning_turn, exhaustion, unresolved, quarantined`). A fully quarantined half is censored at the start. Summaries raise if entries, exits and half terminations do not balance. `exclusions` counts contradictions, quarantined rows and halves, unresolved endings, unknown offsets, inferred and confirmed skips (with positions), occupied gaps and ending-code notes.
- **Comparison.** Restricts to game IDs present in every source and draw, lists half-level omissions and extras per draw, and expresses entries per 100 expected halves (reference halves times the source's draws). For each depth d it uses the exact identity `entries = started + reset_up + reset_land - endings above d (by cause) - jumps landing below d`, so `delta` versus the reference splits exactly into `started` (omissions), pair resets, `third_out`, `winning_turn`, `exhaustion`, `unresolved`, `quarantined` and `jump`; `residual` is zero.
- **Comparison edge cases.** If no game_id is shared by every (source, draw), `compare` raises `ValueError("No matched fixtures: ...")` naming the game IDs per source/draw. A `by` stratum with no reference halves (for example an inning only a simulation plays) has no denominator: it is excluded from `contrast` rather than reported as NaN or zero, so sums over `contrast` cover only defined comparisons. Its halves remain in `omissions` as `extra` with `referenced=False`; `referenced` is True for missing halves and for extra halves inside a referenced stratum, which are still compared.

## Usage

Run from the repository root with `src` on `PYTHONPATH`.

```python
import pandas as pd
from pesisresearch.rotation_exposure import trace, summarize, compare

def half(source, slots, made, runs=None, end="three_outs", draw=0):
    n = len(slots)
    outs = [sum(made[:k]) for k in range(n)]
    return pd.DataFrame(dict(source=source, draw=draw, game_id=1, period=0, inning=0, turn=0,
                             appearance=range(1, n + 1), year=2025, slot=slots,
                             runs=runs or [0] * n, made=made, outs=outs,
                             s=[8 * o for o in outs], end=[""] * (n - 1) + [end]))

rows = pd.concat([
    half("observed", list(range(1, 10)), [0, 0, 1, 0, 0, 1, 0, 0, 1]),
    half("Early", list(range(1, 7)), [0, 1, 0, 1, 0, 1]),   # third out three turns sooner
    half("Jump", [1, 2, 3, 9], [0, 1, 1, 1]),               # skips positions 4-8
], ignore_index=True)
t = trace(rows)
print(t.loc[t.source == "Jump", ["slot", "cursor", "gap", "skipped", "left", "capacity", "ending"]])
exposure, flows, exclusions = summarize(t)
print(flows[flows.source == "Jump"].to_string(index=False))
contrast, omissions = compare(t)
cols = ["source", "depth", "reference", "value", "delta", "third_out", "jump"]
print(contrast.loc[contrast.depth.isin([5, 7]), cols].to_string(index=False))
```

Output:

```text
    slot  cursor  gap          skipped  left  capacity     ending
15     1      -1    0               ()    12        11   continue
16     2       1    0               ()    11        10   continue
17     3       2    0               ()    10         9   continue
18     9       3    5  (4, 5, 6, 7, 8)     4         3  third_out
source  year  inning  from_depth  to_depth      kind  turns
  Jump  2025       0           4         0 third_out      1
  Jump  2025       0          10         4      jump      1
  Jump  2025       0          11        10      step      1
  Jump  2025       0          12        11      step      1
  Jump  2025       0          13        12     start      1
source  depth  reference  value  delta  third_out   jump
 Early      5      100.0    0.0 -100.0     -100.0    0.0
 Early      7      100.0  100.0    0.0        0.0    0.0
  Jump      5      100.0    0.0 -100.0        0.0 -100.0
  Jump      7      100.0    0.0 -100.0        0.0 -100.0
```

Early loses depth 5 to an earlier third out; Jump loses depths 5 and 7 to a jump from ten to four left.

## Local integration hook

Observed rows: `trace(late_order.history(out, data).assign(source="observed", draw=0))` supplies every required column (`year, slot, runs, made, outs, s, end` and the keys). A verified marker distance can be passed as `skip = gap.where(marked)`; leave it missing otherwise. Use the full panel, not the `clean` subset, so that quarantine is applied here.

Simulated rows need counters the simulator does not export today. `LateOrder.record_slots` only receives `slots[..., 1983:]` summed by `left` (`n, out, terminal, score, extension, joker, jump, links, returns`). Either export per-appearance rows from `conditional.turn` for a fixed subset of fixtures and draws (game_id, period, inning, turn, appearance, slot, runs, outs added, pre-turn state and a final-row ending code: terminal, winning chase, clock stop or appearance cap), or add per-(inning, left) accumulators for: first entries vs revisits; departures by next `left` (12 x 12) and by termination cause (third out, winning, explicit stop, censored at 150 appearances); downward moves by skip vs pair reset; pair resets at zero capacity; joker-only turns; and halves started and halves played per fixture/inning/turn so omitted replies can be counted. The aggregate CSVs in `docs/studies/late-results` cannot supply these and must not be used to invent turns.

## Round 3: complete reference support and half-level grouping

The reference halves define the denominator, not the available simulated starts.
Previously, if a matched fixture had only observed inning 0 and only simulated
inning 1, filtering unreferenced strata removed the simulated source completely and
the comparison raised KeyError. Compare now builds a complete
(source, referenced stratum, depth) grid. A **referenced** stratum with zero
simulated starts reports zero entries and the corresponding negative started
component. An **unreferenced** extra stratum remains in omissions, with
referenced=False, and does not receive a fabricated rate. These are different
cases.

The comparison supports half-constant grouping by year, period, inning and turn
(in any distinct nonempty combination). For example:

```python
import pandas as pd
from pesisresearch.rotation_exposure import trace, compare

rows = pd.DataFrame([
    dict(source=source, draw=draw, game_id=1, year=2025, period=1, inning=3,
         turn=turn, appearance=1, slot=1, runs=0, made=3, outs=0, s=0,
         end="three_outs")
    for source, draw, turn in [
        ("observed", 0, 0), ("observed", 0, 1),
        ("M", 0, 0), ("M", 1, 0), ("M", 1, 1)]
])
c, omissions = compare(trace(rows), by=("year", "period", "inning", "turn"))
print(c.loc[c.depth.eq(12), ["turn", "reference", "value", "delta", "started", "residual"]])
assert c.residual.abs().max() < 1e-12
assert omissions.status.tolist() == ["missing"]
```

At depth 12 the opening half has zero difference, while the reply has reference
100, simulated 50, delta -50 and started -50 (one of two draws omitted it).
The residual is zero. Match years must agree across sources and draws for a
matched fixture. This is a structural diagnostic, not model training.

### Two-out continuation review on private traces

Outs, base occupancy, prior runs, appearance and pre-play score margin change
within a half. Do **not** pass these fields to compare: conditioning a flow
identity on a changing state without tracking transitions into and out of that
state is invalid. The API now explicitly rejects these groupings with a clear
ValueError instead of a KeyError. Use a separate appearance-level rate table
for the local study in issue #30 instead.

The local reviewer should retain the full raw trace and join any additional
pre-turn state (e.g. batting-side score margin or terminal transition code) by
the unique (source, draw, game_id, period, inning, turn, appearance) key;
trace intentionally retains only its defined columns. Confirm data from the
same pinned 898-fixture panel, four streams x 32 draws, and a complete manifest
of expected fixtures and draws. Entirely absent draws cannot be inferred from
appearance rows alone. Report the quarantined suffixes and unresolved outcomes
separately rather than treating them as definite third outs or excluding them
unreported.

For the next non-scoring continuation diagnostic:
- In regulation fourth innings, focus on two outs, appearances 4-5, then
  repeat at 6-7 as an adjacent-state comparison. Stratify by opening/reply,
  base mask, slot group, depth and score margin (ahead, tied/down 1-2, down 3+),
  using only pre-play state. Use pooled strata first; finer margins/year are
  prespecified sensitivity with missing-support counts.
- On observed and simulated rows separately, count eligible appearances,
  verified third outs or simulated terminal codes (keep the labels distinct),
  winning replies, clock stops, unknown/unresolved outcomes, and scoring versus
  non-scoring continuations. For non-scoring continuations with known successor,
  record next base mask and next outs. Never reconstruct a missing successor
  from later outcomes or equate simulator state 24 with verified third outs.
- Standardize each source's conditional outcome-category rates to the same
  observed pre-play state mixture on shared support; retain observed and
  simulated denominators and excluded counts. Report absolute differences by
  category, then paired stream stability and match-date resampling uncertainty.
  Changing state distributions and transition probabilities are separate
  mechanisms; an observed discrepancy is not by itself a causal defense or
  batter effect. Compare non-scoring continuation categories across margins
  before proposing any adjustment to the terminal kernel.
- Keep the paired trace parity and existing full historical forecast validation
  separate; never use reduced trace draws as the full 10,000-trial forecast.
  No historical results or simulator correction are claimed by this diagnostic PR.

Run in the existing pinned project environment from a disposable checkout:
```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -p test_rotation_exposure.py -v
python -m unittest discover -s tests
```

### Optional appearance-level reply audit (issue #30 follow-up)

The separate diagnostic module `pesisresearch.reply_continuations` implements
the appearance-5 versus appearances-6–8 comparison. It does not change
`compare`, the simulator, or any model switch.

Input: raw appearance rows (same columns as `rotation_exposure.trace`) plus
integer `margin` = batting-side score minus opponent score **before** the play.
Pass the full half, including earlier appearances and the final record. The
adapter must use inning index 3 and turn index 1 for fourth-inning replies,
state 17 for two outs + first only. An optional `event_reason` can retain
independently verified observed runner/batter out or double-haavoittui evidence.
Never set that label from the successor mask or simulator terminal state alone.
The trace's `third_out` means outs + made >= 3, not verified historical identity.

Run from the pinned #27 checkout (PowerShell; input/output paths remain local):

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -p test_reply_continuations.py -v
python -m unittest discover -s tests -p test_rotation_exposure.py -v
python -m unittest discover -s tests
```

Local integration example (call from the existing trace adapter, with private
`raw_rows` already loaded):

```python
from pesisresearch.reply_continuations import entries, standardized, followup

# Verify the fixture/draw manifest BEFORE filtering: exactly the same pinned
# 898 games and four 32-draw streams, plus observed draw zero. Use distinct
# source labels for separate streams and a common matched fixture panel.
x = entries(raw_rows)
sources = ["observed", *sorted(set(raw_rows.source) - {"observed"})]
rates, cells = standardized(x, sources=sources)
later, later_cells = followup(x, sources=sources)
# Finer year sensitivity, or use left instead of regular to include jokers:
rates_year, cells_year = standardized(
    x, strata=("year", "appearance", "slot", "regular", "margin"), sources=sources
)
# Caller keeps independent event evidence for adjudication, not classification.
if "event_reason" in x:
    evidence = x[x.source.eq("observed")].groupby(
        ["appearance", "category", "event_reason"], dropna=False
    ).size()
```

Both tables use exact appearance, exact batting slot (including jokers),
remaining regular capacity after skips, and exact margin by default. Choose
any coarser margin grouping deliberately in the adapter and report the mapping.
Both windows are summarized independently, retaining exact appearance within
6–8. Cells without all requested sources are not assigned a zero outcome
rate. The rates are scaled to the *matched* observed count, not the complete
reference count, with both counts and raw model denominators reported.
Earlier terminal, winning, rotation exhaustion, unresolved and quarantined
outcomes are separate from empty-base continuations. The latter requires an
actual non-scoring successor in the same half. No runner-out or double
haavoittui identity is inferred. The immediate categories sum to one on
shared support, including unknown/quarantined outcomes.

The follow-up table compares remaining runs and appearances after the target
play, conditional on realized first-and-second or empty continuation;
no complete follow-up means no estimate. It standardizes complete-case means
to observed state/category frequencies only where all sources contain at
least one complete follow-up. Both all and complete denominators are returned;
censoring can bias complete-case means, so inspect coverage before using them.
A winning reply or rotation exhaustion is an actual end of the played half,
not a counterfactual uncensored scoring opportunity. Entries within a half
can overlap. Compare streams and bootstrap match dates through the local
adapter, not independent entry rows. This is diagnostic estimation, not a
causal or predictive adjustment. Do not select or promote a model solely from
these comparisons. Private trace results, pinned full tests and historical
validation remain pending.
