# Empty-base audit for #27 and #30

Read-only review of #40 at 8740c41. The historical question concerns
P(next state 16 | origin, run band, eligible next appearance). Prioritize
17 with no runs and 23 with scoring. State 16 means two outs and nobody on.
State 24 ends a half. Both have remainder zero modulo eight, so always test
for a terminal destination before using the mask. No historical run here.

## Verified paths and checks in priority order

Paths below are relative to src. The code establishes possible mechanisms.
Their frequency and contribution to the historical gap remain unmeasured.

1. **Check appearance boundaries against snapshots first.**
   bayespesissim/reconstruction/replay.py play clears an identified actor's
   prior base on removal or movement. An out, haavoittui or paloi prefix
   marks removal. In replay, outs are counted separately from the out stat.
   A caught-hit removal can therefore clear occupancy without adding an out.
   replay compares projected and feed occupancy, records disagreements and
   resynchronizes to the observed snapshot. Missing snapshots skip that update.
   Check snapshot flags and first_before through third_after in sequence
   order. A skip increments skips without incrementing the appearance number,
   can flag skip_with_runners and can share an appearance with earlier events.
   No ordinary skip instruction directly clears all bases. Inspect
   pesisresearch/removals.py wounds and tag for actor/action alignment.
   Neither a mask change nor a gap identifies who was removed.

   bayespesissim/data/appearances.py run groups by HALF_KEYS and appearance,
   uses the first occupancy and out count, sums runs_added and outs_added,
   and retains the maximum announcement flag. bayespesissim/data/features.py
   build filters to announced rows with fewer than three starting outs,
   shifts the retained sequence and censors final winning_turn rows via usable.
   Its 4 × outs + occupant count and runs × 13 + next are coarse features.
   bayespesissim/simulation/transitions.py prepare independently takes the
   first pre-play bitmask (weights 1, 2, 4), merges by appearance, computes
   s = 8 × outs + mask and shifts s within HALF_KEYS, filling the tail with 24.
   The shift follows table order. Verify sequence order and retained keys
   before comparing. If an intervening record is filtered, the later start
   can supply the target. An empty next start need not match an intermediate
   snapshot. A final empty snapshot cannot by itself create a live target.

2. **Compare like-for-like training support.**
   transitions.py kernel tabulates (s, runs, t), optionally time weighted,
   and normalizes over runs and destinations together. expectancy supplies
   run values. bayespesissim/simulation/batting_roles.py tables uses earlier
   years, estimates policy before filtering usable and fits kernels afterwards.
   kernels adds 120 times the common distribution to each role's counts,
   normalizes, multiplies by exp(ability × (runs + V(t) − V(s))) and normalizes
   the flattened CDF. Pooling can introduce state 16 into a sparse role.
   A finite multiplicative tilt alone cannot create mass from zero.
   Removing terminal outcomes changes the joint denominator. Removing only
   terminal mass at fixed relative live weights leaves the live ratio unchanged.

   pesisresearch/event_study.py run and its nested historical filter use
   earlier usable states. With exclude_rotation they remove only terminal
   rotation_candidate transitions and rebuild role kernels and label inputs.
   pesisresearch/order_clock.py OrderClock.rule_options maps FourthOpen to
   stage 2 and CleanClock to PairClock stage 6. The clean invocation passes
   exclude_rotation=True. Check the actual archived invocation and training
   cohort before comparing their CDFs.

3. **Separate first-base conditioning from loaded-base sampling.**
   pesisresearch/opportunity.py labels matches starting runner and tagged
   event, assigning label 2 to unconfirmed cases including pickoffs.
   pesisresearch/rates.py sources uses confirmed labels for rate fitting.
   pesisresearch/conditional.py credit_tables smooths joint labels and items,
   checks that their marginal CDF reproduces the base and builds conditional
   CDFs. In turn, state 17 can use proposal_rate and first_draw or
   partition_draw. A negative proposal falls back to the base CDF. An altered
   success mixture can change empty mass even with fixed within-class weights.
   Loaded state 23 takes the base proposal in the first-only intervention.
   Where active, skill, pressure or late rejection steps alter accepted mass.
   Record the actual accepted distribution. In the pressure retry branch,
   turn uses choose with the slot probability or the base fallback. Do not
   assume a single tilted proposal if initial and retry distributions differ.

4. **Compare sampled items to actual continuations.**
   conditional.py choose and turn sample flattened joint items. turn decodes
   runs as item // 25 and state as item % 25. Items 16 and 41 both leave
   state 16, scoring zero and one respectively. The owner fallback in
   track_owners or next_owners acts after acceptance. It does not redraw the
   current destination. Regular skip selection checks an already-empty mask.
   Joker availability, debit_jump and after_pair can affect future exposure.
   turn returns on state 24, reaching the target or exhaustion. chase_target
   allows a tie to clinch some matches. A live sampled item can thus have no
   following batter. Quantify selection into the continuing sample separately
   before attributing a discrepancy to the kernel.

## Private mapping and CLI

Run from the repository root in Git Bash with the project environment active.
Use fresh private output paths. The two modules are independent.

~~~bash
PYTHONPATH=src python -m pesisresearch.empty_base_kernel --demo
PYTHONPATH=src python -m pesisresearch.empty_base_encoding "$rows" "$fixtures" --events "$events" --items "$items" > "$audit"
PYTHONPATH=src python -m pesisresearch.empty_base_kernel --weights "$weights" > "$mass"
~~~

Set shell variables to the corresponding CSV paths first. Omit either optional
evidence flag if unavailable. No historical inputs are included.

* Use the [#40 appearance and fixture schema](reply-destinations.md), complete
  fourth replies including excluded suffixes, pre-play margin and every
  game/draw including zero replies. Use public source labels. Check missing
  tails and missing entire draws against upstream manifests. Call
  empty_base_encoding.prepare(rows, fixtures, events=None, items=None)
  then summarize(anchors, panel). Only the latter is aggregate.
* Both optional tables use source, draw, game_id, period, inning, turn,
  appearance. One row per supplied key. Map original appearance keys before
  any renumbering. For events sort by sequence and supply before_mask,
  after_mask, before_outs, after_outs from the first and last snapshots,
  event_runs and event_made summed over that appearance, and ambiguous
  (1 when unreliable, 0 otherwise). Preserve missing measurements as blanks.
  Compare independently constructed evidence. Copying the target into
  after_mask makes the check circular. For items supply the accepted item
  from the simulation before any stop override. Never synthesize it from
  the successor. Retain all original labels privately.
* The validator shifts within each ordered half before selecting origins.
  Stops, excluded successors, state_16 and other_live partition the count.
  Raw retains quarantined rows. Eligible follows #27 trace. Sum count over
  evidence and joker groups to reconcile #40 full state_16 in the same year,
  mode, source and scoring band. live, empty_count and empty_given_live are
  repeated totals across those groups. Read once per cell. Undefined rates
  are blank. Use per_draw for model counts. next_gap and next_unknown flag
  successor order evidence. Error and terminal flags overlap. Ambiguous
  evidence remains separate, and check is aligned when at least one source
  aligns without a decisive conflict. Censored live draws cannot verify a
  next appearance. Winning and terminal codes certify neither wins nor outs.

## Probability tables

empty_base_kernel.attribute accepts one fixed context per origin in a file.
Supply all 125 item rows for each included s (17 or 23), with item and a
binary allowed support mask. Mark impossible bins zero, including any
decrease in outs. The caller must supply pesäpallo-specific legal support
from the actual model. Optional columns in order are empirical (integer
counts), pooled (probabilities after backoff), contextual (final accepted
probabilities), sampled (integer counts from that same context). Difference
CDFs first, preserving item order. Exclude no terminal draws. Zero counts,
missing stages and unsupported ratios remain explicit. Partial columns,
off-support mass and probability sums outside 1e-12 fail. Only pooling may
expand support between consecutive available stages. Supply any proposal
mixture expansion upstream of the multiplicative step. reweight normalizes
one probability vector times nonnegative factors.

For each run band the three joint masses sum to mass. delta_empty is the
change in joint empty mass from the immediately preceding stage. Compare
empty_given_live separately. The sampled difference includes sampling error.
A missing stage prevents adjacent attribution. A fixed-context table cannot
recover chase censoring, exposure mix or an unavailable historical proposal.

The synthetic demo calls the real transitions.kernel with all states supported.
It adds one toy role terminal count to 120 common pseudo-counts, halves empty
acceptance, then takes 1,000 deterministic midpoint quantiles. For 17, joint
empty mass goes 0.25 → 30/121 → 15/106 → 0.142. For 23 it goes 0.5 → 60/121
→ 30/91 → 0.330. These illustrative weights estimate no historical effects.
The separate encoding fixture per source has one empty in three continuing
scoreless 17 plays, one empty in one scoring 23 play and one scoring 17 stop.
