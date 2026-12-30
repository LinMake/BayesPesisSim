# Rotation and loaded-reply audit for #30

Independent follow-up to #27. No changes to TrackRun2, simulator, RNG or study
selection. Historical validation pending. Use archived 2023–26 appearance traces
from the same fixtures, one complete source per model and seed. Include the
observed replay once with draw 0. Check fixture and draw manifests separately.
The helper rejects different game panels but cannot detect a draw missing
entirely or a truncated half ending on a plausible last play.

## Private input

Map complete regulation halves to the #27 trace schema before filtering anything.
CSV fields are source, draw, game_id, period (0–1), inning (0–3), turn (reply 1),
appearance (1-based), year, slot (1–12), runs, made (outs made), outs (pre-play),
s (8 times outs plus base mask), end (including winning_turn), and margin
(pre-play batting-side period score minus opponent score). Optional skip is an
observed skip distance. Keep known winning plays even when the next state is
censored. Never reconstruct appearance rows from aggregate reports.

Optional binary evidence columns use blanks for unknown. Join by source, draw,
game_id, period, inning, turn and appearance. Verify the origin-3 runner against
the scoring record before setting third_scored. Set same_third only if third was
occupied before both adjacent appearances and identities are known (1 same,
0 replaced). Record attempt for a confirmed send (1) or deliberate hold (0),
success for a confirmed attempt outcome. Keep ambiguous decisions blank. No
identity or attempt is inferred from run totals. Any known third_scored on a
confirmed send also supplies its outcome. Exclude no rows upstream for missing
identities. Keep all private files outside Git.

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_reply_structure.py'
PYTHONPATH=src python -m unittest discover -s tests -p 'test_rotation_exposure.py'
PYTHONPATH=src python -m unittest discover -s tests -p 'test_reply_continuations.py'
PYTHONPATH=src python -m pesisresearch.reply_structure "$HOME/appearances.csv" "$HOME/reply-audit-01"
~~~

The output directory must be new. For large panels run one season and stream
at a time with its matched observations. Do not double-count repeated observed
controls. No simulation or random sampling occurs here.

## Review sequence

1. Reconcile omissions.csv by missing versus extra halves and inspect fourth
   replies separately. In depths.csv require near-zero accounting residuals.
   Compare early exits, jumps and resets at depths 3 and 1.
2. In states.csv compare exact pre-play margin, outs and remaining regular
   batters after skips. Rates per 100 use observed halves times source draws.
   A missing state stays blank. Deltas are model minus observed on shared cells.
   Review support, quarantine and flagged endings before interpreting differences.
   Counts pool draws. Unknown opening offsets limit skip interpretation.
3. In loaded.csv start with priority rows (previously loaded with one out,
   now loaded with two outs in the fourth reply). Compare 2023 against each
   later season by previous and current role (1–3, 4–6, 7–9, jokers) and
   previous scoreless status. In continuity.csv split further by runner
   continuity, with −1 unknown. Use summed counts when collapsing cells.
4. Any-run rate uses clean third-occupied chances. Success rate uses only
   confirmed attempts with known outcomes. Check raw winning runs against
   clean winning runs, and reconcile clean runs to third scores, other runs
   and unattributed runs. Quarantined suffixes stay in raw totals only.
   Winning endings follow #27 precedence. Missing rows and unknown decisions
   cannot establish a zero rate.

## Decisions from prior issue reports

| Evidence | Decision |
|---|---|
| [Route adjustment](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-8104909750) | Reject both versions. The 2023 advantage failed to repeat. |
| [Second-only selection](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-8223521523) | Keep exploratory. Match-level gain inconclusive. |
| [Role-aware execution](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-8225146408) | Revise. Gains in 2026 came with earlier losses. |
| [Half-credit rule](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-8227109051) | Stop at the event stage. It trailed CountOnly. |

Require repeatable differences outside 2023 and adequate shared support before
proposing another adjustment. These are descriptive tables. They do not prove
causation, match improvement or profitability.
