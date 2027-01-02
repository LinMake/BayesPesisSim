# Private replay context capture for #43

Use only with the frozen CleanClock and FourthOpen paths. No launcher,
production function, default or archive is modified. Historical verification
is pending. Archive-only use does not run a simulation.

## What is observable

A complete #42 simulated fourth-reply archive supplies the ordered states and
slots. Join the independently saved accepted items on the full key first if
available. Never calculate an accepted item from the next recorded state.
A target or exhaustion can end the half after a live item. These records
alone do not recover the side effect draw, ability index, HB3 probability,
batter vector, tracked owner or runner adjustment.

Use role_context_capture.reconcile(archive) without a replay to obtain
private anchors with explicit availability flags. It retains a supplied
item. Missing exact inputs remain unavailable. Pass the result with a
matching #43 Fit to diagnostics to inspect empirical and pooled support.
Do not substitute posterior means, unverified zero shifts or retrospective
outcome labels.

## Opt-in mechanism

The adapter checks conditional.py against the normalized SHA-256 of #43's
source and compiles private copies of conditional.games and conditional.turn
with Numba. It fails on different source, missing Python source or disabled
JIT. Only the regulation call is redirected. Other innings still consume
their normal draws. The original turn handles extra innings. The original
RNG, retries, identity lookup, pair resets, skips, joker choice and cursor
updates execute in their original order. No global patch or Python callback
is installed. The buffer records every fourth reply including non-anchor
plays so incomplete joins can be detected.

Before the proposal uniform, record state, one-based slot, realized grid
index, first owner, side and chase target. After rejection sampling and
clock updates, record accepted item and overlapping terminal, target and
exhaustion indicators. A target hit may clinch a tie. It is not independent
winning evidence. The 40-wide matchup path uses the immutable input arrays
at these recorded indices. For state 17 the original raw rate is
probs[k,side,slot-1,2]. A negative value selects the base fallback. The
owner is zero-based with 12 the engine's unknown category. Even for 12
read the actual matchup entry. For 23 no first-only probability or runner
shift applies. For both, copy the exact skills[k,side,slot-1,s,:] vector.
Arrays must remain unchanged during the call. Use only validated production
inputs and matching package versions. The adapter is scoped to these arms.

## Tiny paired check before any scaling

First run the synthetic tests in Git Bash in the project environment.

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p test_role_kernel_trace.py
PYTHONPATH=src python -m unittest discover -s tests -p test_role_context_capture.py
~~~

For a separately authorized local check, have the private runner supply the
exact arguments passed by second.synchronized to conditional.games. Use
one fixture, the original stream and the original draw prefix. Preserve the
fixture's original seed offset using the full trial stride. For fixture
index i the first seed is 100000000 + stream_offset + (year−2023)×10000000
+ i×original_trials. Start rep at zero because its parity determines batting
order. A changed trial count changes the stride for subsequent fixtures.
Never use a compacted fixture index or skip over excluded games. For an
archive with selected draws replay from the beginning and select matching
draws after capture. draw_start only labels rows. It never advances the RNG.
Use globally distinct draw labels across streams.

~~~python
import numpy as np
from pesisresearch import conditional, role_context_capture as rc

# kwargs is the original games keyword mapping, using the tiny prefix above.
control = conditional.games(**kwargs)
recorded, private = rc.capture(model, year, fixture_ids, draw_start, **kwargs)
for left, right in zip(control, recorded):
    np.testing.assert_array_equal(left, right)
anchors = rc.reconcile(archive, private)
summary = rc.diagnostics(fitted, anchors)
~~~

Use the exact original base CDF, extra tables, regulation theta, effects,
choices, tracking, targets, probabilities, skill and matchup arrays. Pass
rule 6 with the original 150-appearance inning policy for CleanClock, rule
2 without that policy for FourthOpen. Use paired=True, target=4, audit=2.
Check the pinned simulator, model and fixture fingerprints before replay.
Stop on any mismatch. The buffer alone costs 21,600 bytes per fixture-draw,
plus the private frame and copied skill vectors. Keep batches small.

## Coverage and reporting

Restrict archive to the same simulated model, year and fourth replies.
Required columns are source, year, game_id, draw, period, inning (3), turn
(1), appearance starting at 1, s and slot. Include item, runs and boolean
stop for independent checks where available. Enforce unique keys and
one-to-one coverage before restricting to 17 and 23. Missing item column
leaves item_checked false. Require item_checked for item parity claims.
A whole reply absent on both sides is invisible here. Reconcile independently
against the original #42 fixture manifest and zero-reply counts.

Only share the grouped diagnostics after reviewing support. Keep the
archive, capture and anchors private. The report retains model, year, state,
production role, slot group, appearance band, stage and availability status.
Conditional rates use summed empty mass divided by summed live mass within
each group. Combine batches by summing these masses and counts before
division. Compare like coverage. An unavailable stage is not a zero result.
No observed outcomes or forecast changes are implied by replay parity.
