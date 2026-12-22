# Running milestones 1 and 2

Use the existing bayespesis Conda interpreter. No dependency changes. In VS Code run each file as a Python file or execute its single cell. The scripts use the existing editable installation and config/local.yaml. Read only trusted local pickle archives.

```powershell
conda activate bayespesis
python scripts/08_audit_history.py
python scripts/09_validate_research.py
```

Each script creates a fresh UTC-stamped folder in outputs/research (or under PESIS_OUTPUT). Open report.md first. A completed run has manifest.json with code and input SHA-256 fingerprints, configuration, commit, environment and output hashes. An interrupted folder without a manifest is incomplete. Keep complete folders as local evidence. No files are automatically promoted to training.

## 08 — historical data audit

The default range is 2005–2026 in config/research.yaml. The catalogue determines seasonseries identifiers. The audit loads the player archive once and processes one game archive at a time. Reading and hashing the large player file can take time before the phase progress bar starts. Close other memory-heavy applications if necessary.

| File | Question |
| --- | --- |
| inventory.csv | Which catalogue phases, local files and ML rows exist for the four summer leagues and men's winter competitions? File presence alone does not establish compatibility. |
| coverage.csv, coverage_phase.csv | How many men's Superpesis source rows, fixtures, identities, snapshots, coordinate groups, announcements and quality checks are present? Totals are source rows or observations, not necessarily unique games. |
| games.csv, review.csv, file_errors.csv | Which games fail fixture, score, roster or replay checks? Look at error and flag columns. Review file errors even if a report was written. |
| availability.csv | How many games have consistent raw scores and winners, 24 matched player records, at least one observed runner or at least one coordinate pair? |
| fields.csv | Which original statistical tags occur in each archive, including repeated keys? |
| player_issues.csv, official_id_issues.csv | Which canonical roster identities, teams, slots or batting announcement counts require investigation? Ambiguous official matches are unavailable. |
| component_checks.csv | Where the requisite columns exist, how often do archived point-hit out and caught totals disagree with sums over four bases? |
| previous_player_audit.csv | Optional aggregate of the earlier step 02b audit. This does not extend its 44-field reconciliation to earlier years. |
| selection.csv | How do mean regulation runs and home-win rates differ by structural screen and warning status? Missing scores have their own denominator. |

The deep replay covers Miesten Superpesis archives, including alternate phase files for inspection. Interpret phase using the catalogue and season rules. A catalogue phase may be an exhibition or a winter competition. A catalogue entry with no local games is an investigation lead, not proof of missing official matches. Phase -1 means an archive with no phase suffix. For example, 2015 has seasonseries 156 and 180 raw games in the observed legacy file. They were absent from the combined ML table at development time. Check the original schedule before assigning a phase. Never silently assign these games to phase 1.

The structural screen requires agreement with both results sources on date, teams and result, replayed scores and winner, lineup and pitcher coverage, recognized distinct team IDs, no duplicate game identity and phase 1–3. The warning-free subset additionally requires no sampled replay exceptions. Neither screen authorizes automatic inclusion. Review the individual player gaps separately. Snapshots count repeated observations. A coordinate pair establishes presence, not quality. Starts are non-contest announcements and can differ under historical tagging conventions. Duplicate source IDs and repeated tags do not establish chronological order.

The replay uses the current rules implementation as a probe. Pre-2021 formats are unverified. Review changes in observed period patterns, contest lengths and substitutions against [the historical rules notes](roadmap.md) and [the player audit](data-integrity.md). Local archives from the same provider cannot establish external completeness. No network downloads or automatic repairs occur.

## 09 — validation and baseline freeze

08 is independent of 09. For H00 use existing outputs from 01–05. The evaluator requires matches.csv, joint_season.csv, states.parquet and predictions.csv. The optional ignored data/benchmark.csv contains game_id and probability for all evaluation games. This is the archived 22/6 home-win probability. Omit the file if unavailable. No estimator is retrained. The fit cutoff is the first excluded calendar date, measured from the archive origin. The script checks the declared cutoff and fixture alignment, which cannot prove every source feature was available.

- forecasts.csv freezes home probabilities and declared cutoffs. folds.csv describes preseason history, with ongoing weekly updates inside each year. The 2021–26 reference has 900 evaluation fixtures, including 448 in 2025–26.
- metrics.csv includes each year, all years and recent (2025–26 including unpriced fixtures). Select segment all for overall results. Phase labels preserve the original codes. Early and late are approximately the first and last 10% of fixtures within a season, tied dates kept together.
- calibration.csv gives occupied equal-width bins. Calibration intercept and slope come from a joint logistic fit, with undefined cases blank. AUC is undefined in one-class slices. Lower log loss, Brier and ECE are better. Higher AUC is better.
- paired.csv contains model minus roles loss differences and 95% paired date-bootstrap intervals. Negative favors the candidate. stability.csv summarizes yearly log loss. The bootstrap here resamples saved forecasts, independently of the expensive step 06 parameter refits.
- event_joint.csv and event_binary.csv evaluate the existing league and role transition tables on actual held-out states and batting roles. Roles 0–3 represent slots 1–3, 4–6, 7–9 and jokers. Tables use earlier seasons only, with 120 pooled observations per role/state. Outcomes are runs and next state, plus any run and turn ending. Censored rows follow the existing usable flag. Log loss floors assigned probabilities at 1e-10. Count unseen outcomes before interpreting the score. These diagnostics cannot establish first-to-second attempt accuracy or individual player skill.
- Future count forecasts may supply player_forecasts.csv or structure_forecasts.csv in outputs/match_sim/value with game_id, stat, observed, expected, cutoff_day and additionally player_id for players. One row per fixture, statistic and optional player. Include absent observations as blanks. Use the same exclusive cutoff. The baseline does not export these forecasts. Omitted levels are explicitly reported.
- If data/odds.csv exists, prices.csv records the exact 442-fixture reference cohort and payout warnings. Game 128899 was retained for consistency. Check reference_strategy.csv first, then bankroll.csv, bets.csv, daily.csv and edge_returns.csv. The ledgers represent the continuous account. Annual summaries independently restart. Losing streaks use date then game ID. Removing five largest winning profits holds stakes fixed and is not a counterfactual Kelly rerun.
- A matching step 06 checkpoint set enables 90 strategies for roles. The other models receive 30 unfiltered strategies each. An incomplete or different hash skips the filtered grid without launching jobs. Do not copy uncertainty estimates between models. The code mirrors the existing cache key. Recheck that contract if the simulator changes.

To test another model, use a separate output directory containing the corresponding inputs and an aligned predictions.csv. Give each new probability column a unique name and preserve roles as the comparator. All columns in this file must share the declared cutoff schedule. Change experiment, parent and change in the research config. Do not replace the original H00 folder. A model with a different schedule or uncertainty generator needs its own cutoff or checkpoint adapter.

For H00, step06_check.csv compares bets, final balances and drawdowns with the previous roles ledger if available. Expect 270/270 with the original 90-strategy grid and matching draws. Investigate differences before using the run as a baseline.

See [the full research plan](research-plan.md) for promotion criteria and the experiment report template.

## 10 and 11 — earlier history

Run 10_build_history.py after 08. It reads the newest completed historical audit in the same output directory, selects dated phase 1 and 2 archives through 2020, and tests the extraction against 2021 before saving additional appearances. Unphased exports remain separate. Use the corrected audit with legacy_overlap.csv. The selection table covers all years for transparency. H00 retains every original 2021+ fixture including special formats.

Run 11_history_study.py after 09 and 10 for 35 historical variants and one control. The matched 1,000-trial control must reproduce the archived roles forecasts. Use the default configuration for this regression. Select a smaller study from the project root using the following example with src on PYTHONPATH.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pesisresearch.horizon --branches population roles --starts 2019 2005 --trials 1000
```

Only a snapshot containing manifest.json is complete. These studies report 30 common unfiltered strategies per model. The uncertainty draws of the original model cannot be used for variants.

The following optional commands run the support decomposition, build sensitivity-only tables, compare those tables, and repeat the main comparisons with fresh independent seeds. Run them after step 11 from the repository root with the same interpreter. The replication runs millions of simulated matches.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pesisresearch.support
python -m pesisresearch.sensitivity
python -c "from pesisresearch.sensitivity import compare; compare()"
python -m pesisresearch.replication --names H00 H05_population H05_roles H03_abilities H05_abilities H05_combined
```

## First-base advancement studies

Run 02b and 10 first, then use the same local configuration throughout.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python scripts/12_audit_opportunities.py
python scripts/13_event_study.py
python scripts/14_advancement_studies.py
```

Script 12 verifies the opportunity labels. Script 13 runs the 2021-onward context screen. Script 14 calculates the pre-2023 choices and repeats the population memory, player shrinkage and player memory screens in order. It reads the latest completed E snapshot. Use a separate output directory for a fresh research sequence. Each screen simulates 1,000 matches per fixture and candidate. Allow time for millions of simulations.

Read [the design](studies/advancement-design.md), [history replication](studies/H-replication.md), [context](studies/E.md) and [population memory](studies/T.md). The production model remains unchanged.

After script 14 run `python -m pesisresearch.increments` for direct comparisons. See [batter shrinkage](studies/B.md) and [batter memory](studies/BT.md).
See [hierarchical advancement results](studies/HB.md) and [reproduction commands](studies/HB-method.md) after the Beta screens.
Follow with [simulation precision](studies/MC.md) and [out-specific skills directly on HB3](studies/OS.md).

## Separate advances from second and third

Follow the [audit and simulation commands](studies/advance-audit.md), then run the checks below. [Second-to-third results](studies/Second.md) and [scoring results](studies/Third.md) use the same matched HB3 controls. Annual controls must reproduce the archived Matched study byte for byte. Aggregate CSVs are in the resulting research snapshots. A repeat uses a separate seed range and does not add new fixtures.

```powershell
python -m pesisresearch.advance_report Second
python -m pesisresearch.advance_report Third
python -m pesisresearch.second --base 2 --repeat Context
python -m pesisresearch.advance_diagnostics
```
See [joker availability](studies/joker-availability.md) for the next isolated check and reproduction commands.
For the next tactical experiments see [joker decisions](studies/joker-decisions.md) and [the reconstruction procedure](studies/joker-method.md).
Continue with [scoring joker timing and attempts](studies/attempts.md) and [the matched experiment commands](studies/attempt-method.md).

## Regulation structure and scoring joker choice

After the preceding experiments, reuse the same output root and Python path. Review the [structure comparison](studies/structure.md) before the [scoring joker experiments](studies/scorer-policy.md).

```powershell
python -m pesisresearch.structure_check
python -m pesisresearch.structure_report
python -m pesisresearch.scorer_policy
python -m pesisresearch.scorer_policy --follow
python -m pesisresearch.scorer_report
python -m unittest discover -s tests
```

StructureReport and ScorerResults contain the aggregate CSVs. Keep individual histories, prices and simulation traces local.

Continue with [fourth-inning and rotation tests](studies/stopping-method.md) and review the [matched results and unresolved rotation discrepancy](studies/stopping.md).

Next run the [remaining-batter experiments](studies/rotation-method.md) and compare [rotation, forecast and bankroll results](studies/rotation.md).

Follow with [third outs, interrupted turns and extensions](studies/turn-method.md) and review the [matched results](studies/turns.md).

Continue with [multiple outs, wounds and out accumulation](studies/removal-method.md) and the [rolling results](studies/removals.md).

Next run the [early batting experiments](studies/early-method.md) and compare [first outs, batter wounds and tactical skips](studies/early.md).

For the Player branch, run the [hierarchical batter experiments](studies/hitter-method.md) and compare [individual, match and bankroll results](studies/hitter.md).

Then isolate [the original batter term and Reach](studies/reach-weight-method.md) and review [replacement, partial weights and Runner results](studies/reach-weight.md).

## Reach weights and runner abilities

See [matched results](studies/ability.md) and [reproduction steps](studies/ability-method.md).

For sampled runners, see [historical runner validation](studies/runner-validation.md)
and [joint player abilities and team defense](studies/joint-matches.md).
Then check [independent seeds and separate first-base attempts and success](studies/first-attempt.md).
The [hold and pickoff audit](studies/first-holds.md) compares simulated and observed first-base frequencies.
Continue with [empty-base reach and batting rotation](studies/reach-rotation.md) to trace how those situations arise.
Then run [fourth-inning termination and OpenOrder](studies/fourth-order.md) to test regulation exposure on TrackRun2.

Next, compare [first-inning sequences, regular skips and joker usage](studies/inning-policy.md) on FourthOpen.

Then [audit remaining jokers and test call and slot decisions by appearance](studies/joker-remaining.md).

Next [reconstruct regular positions, skips and run-pair extensions](studies/order-clock.md) on FourthOpen.

Then [check interrupted turns, recorded skips and late rotation pressure](studies/late-order.md) on CleanClock.
