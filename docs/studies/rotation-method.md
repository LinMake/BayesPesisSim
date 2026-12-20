# Testing explanations for excess rotation endings

After [the stopping study](stopping-method.md), run from the project root using the same data and environment.

```powershell
python -m pesisresearch.rotation
python -m pesisresearch.rotation --opening
python -m pesisresearch.rotation --anchor
python -m pesisresearch.rotation_report
python -m unittest discover -s tests
```

RotationResults contains the publication CSVs. The two follow-ups use Scoring independently. The report verifies matching parameters, fixtures and labels, compares the four annual Playoff control files byte for byte, and checks exposure and run totals. Player is the archived forecast benchmark. See the [experiment results](rotation.md).

## Replay

Follow the [rule interpretation and exceptions](stopping-method.md). Use one regular position for each numbered batter plus any implied intervening skips, one bit per used joker, and reset regular capacity after a completed pair of runs. The count just before a play includes the current batter. The first regular of a later half has unknown initial skips. Count zero initial skips there. For earlier regulars, advancing around the order is a proxy. Substitutions, interrupted appearances and missing announcements can all resemble skips. Do not equate every cursor gap with a tactical decision.

A replay stop means no slots remain after updating runs and usage. A third out on the same play takes precedence. Candidate labels come from the earlier reconstruction. They are imperfect and use a different counting method. Out-of-range positions stay in match totals but are excluded from remaining-batter summaries and offset estimation. See [replay checks](rotation-replay.csv). The matched column of [the depth table](rotation-depth.csv) sums observed out frequencies by starting state and slot across the four evaluation seasons. It is a descriptive comparator only.

## Estimation and contrasts

Fit once before each test season, using usable regulation appearances from 2021 through the preceding season. The training sample excludes invalid remaining counts. Count a real out using the recorded number made, even when a rotation ending was labelled terminal. Include rotation candidates when estimating target frequencies. Remove their terminal transitions when estimating the background distribution, consistent with Clean. Pool by starting state and batting slot with half a count per category. Fit independent regularized log odds adjustments in bands of 1, 2–3, 4–6, 7–9 and 10–12 remaining. The objective uses matched state and slot counts with a zero-centred Gaussian penalty of SD 0.5 and coefficients bounded to ±2.5. See [annual fitted parameters](rotation-offsets.csv).

- Playoff reproduces the previous explicit rules control.
- Last changes only the odds of any out with one batter available.
- Depth extends that out adjustment to the four other bands.
- Scoring adds a term for any run and refits the out coefficient jointly. Runs and outs can occur on the same appearance.
- Opening suppresses empty-base skipping on the first appearance of each half. All later decisions use Scoring.
- Anchor retains the Scoring batter choice. On the first appearance in innings two to four, opening skips change the selected slot without reducing the initial nine-position allowance. A joker opener retains the existing logic. This is a sensitivity test of where to start counting.

Simulate the complete run and destination draw using the existing role and HB3 proposal. Accept each draw in proportion to the exponential of its out and scoring adjustments. Rejected transitions are redrawn for the same batter. A terminal destination proxies the third out after removal of labelled rotation endings. A few unresolved endpoints remain. This adjustment can change player outcome probabilities. Legacy tagged attempt and success diagnostics describe proposals before acceptance and are excluded from the published comparison. Use the realized transitions in the depth and structure tables instead.

All interventions are regulation-only. Each uses 10,000 draws on each of 900 rolling fixtures. Historical structure uses the same 898 eligible matches. The same seeds reset by match draw, but rejected transitions move subsequent random draws. Paired date intervals do not account for model selection or Monte Carlo uncertainty. The hypotheses arose from inspecting these seasons, especially the two opening variants. A future season is needed for independent confirmation.
