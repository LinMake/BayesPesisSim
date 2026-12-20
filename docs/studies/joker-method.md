# Reconstructing and forecasting joker decisions

## What the archive identifies

Use the 2021–26 state and lineup archive. The older extension has incomplete substitution and skipped-batter recording. Sort by game, period, inning, turn and appearance. All 187,697 rows across 21,008 half-innings have contiguous appearance numbers starting at one. Use even rows lacking a reliable destination when the batter is known. A mask records which of slots 10, 11 and 12 have previously appeared in that half-inning. Save the mask **before** the current decision. A new half resets it.

Availability here means a starting slot has not yet been used. It cannot certify injury status, substitution eligibility or the right to bat again. There are 17 observed slot repeats including 15 repeated player appearances. Exclude from the first slot conflict through the end of its half. Keep preceding observations. The candidate remains the announced player throughout. Preserve the observed batter as a separate outcome, including substitutions.

The regular cursor points to the next expected regular slot. It starts at slot 1 in the opening inning of a period. In later innings it remains unknown through the first regular appearance. That appearance anchors subsequent decisions. A regular appearance updates the cursor even after a skip. Joker appearances leave it unchanged. The model learns from the cursor before the decision. Actual later skips cannot be inputs. Excluded early rows still update the used mask. This convention follows HB3. It does not resolve every ambiguity about batting order.

## How to read the experiments

Refit from completed seasons before each of 2023, 2024, 2025 and 2026. Smoothing constants were fixed for the experiment without an optimization sweep. The state includes the eight base masks, zero to two outs and nine possible regular cursors. The first-base HB3 forecast, skipping, transition distributions and tie rules stay fixed. Simulated choices depend exclusively on the announced squad and simulated history.

1. **HB3** uses the original state and cursor table. A draw for an already-used slot falls back to the regular batter. The direct decision benchmark therefore gives used slots zero mass and keeps the remaining slot masses unchanged.
2. **When** estimates the chance of any joker at each state, cursor and used mask. Add 20 pseudo-decisions at HB3's effective call rate. Preserve HB3 relative slot shares. Exhausted masks force regular batting.
3. **Which** changes only the conditional distribution across unused slots. Add 10 pseudo-calls at the prior shares to historical choices in the same context.
4. **Player** scales each available slot by (observed calls + 20) / (expected calls + 20) for its announced player, then renormalizes. Expected calls sum Which probabilities at earlier actual joker decisions. Separate histories for third occupied versus empty. No prior appearances gives factor one. This describes tactical use and can reflect team preferences and substitutions. It is not a causal measure of ability.
5. **Lone** was added after examining third-only errors. For this situation alone, estimate the player factor from earlier third-only decisions. All other states retain Player. This is exploratory even though all fitted counts precede the forecast season.

## Outcomes and controls

The direct score conditions on the observed situation. Score timing on 104,245 eligible non-exhausted decisions and conditional slot selection on 22,724 actual calls with two or three eligible slots. Report natural-log loss, Brier, AUC and ten-bin calibration error for timing. Conditional slot Brier sums squared errors over the three classes. Slot accuracy compares the top slot with the observed slot. Player accuracy compares its announced ID with the actual batter. Joint loss scores the four possible actions, regular or one of three joker slots. Small AUC differences between identical timing models can arise from floating-point ties after normalization. Date-clustered intervals are descriptive and exclude refit uncertainty.

The separate match test samples 10,000 complete matches per fixture and variant using matched draws. It never uses the actual decision history of that fixture. Compare the HB3 result files with the archived Matched run, including runs and extra innings. Check that conditional scoring forecasts stayed equal. Do not select by returns. Report all 30 policies for 2025–26, with quarter Kelly at 10% minimum expected return and a 5% cap as the reference.

## Reproduction

Run after the [advancement screens](advance-audit.md) and archived [matched simulation](OS.md) with the same environment and output root.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pesisresearch.joker_decisions
python -m pesisresearch.joker_decisions --lone
python -m pesisresearch.joker_accuracy
python -m pesisresearch.joker_summary
python -m unittest discover -s tests
```

JokerScore contains the reconstructed local history and decision results. JokerDecisions and JokerLone contain the primary and exploratory simulations. JokerResults contains only aggregate publication tables plus a local snapshot manifest. Keep raw histories, odds and fixture ledgers private.
