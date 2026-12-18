# Historical source audit, December 2026

**Decision.** Test older information in isolated branches. Keep the primary simulation unchanged. Do not equate complete player totals with reliable event timing.

### Sources and identity

The corrected step 08 run opened 62 archives with zero file errors. There were 7,735 game objects but 3,146 belonged to unphased exports whose IDs already occurred in the corresponding season's phase-labelled files. Compare season and game ID before counting records. Keep both versions for diagnosis and never add their observations together. The primary view contains 4,589 distinct fixtures from 2005–26, including 4,409 in the combined ML table. The remaining 180 are the unsuffixed 2015 archive. All 4,589 have matching raw result dates, teams and winners. This does not establish that the schedule is complete.

The 2015 file's set of 180 matches is covered by the phase 1 prizes, officials and spectator tables. Those related tables provide evidence of regular-season membership but share a provider. The primary historical comparison leaves these matches out. Compare their inclusion separately. The audit found 171 score matches and 178 winner matches in the 2015 legacy archive.

### Diagnostic checks

| Observation | 2005–20 including legacy 2015 | 2021–26 |
|---|---:|---:|
| Games | 3,238 | 1,351 |
| Canonical matched lineup rows | 77,273 | 32,399 |
| Missing or ambiguous mapped rows | 429 | 25 |
| Non-contest announcement differences among matched rows | 0 | 0 |
| Announcements outside canonical roster | 16 | 0 |
| Runner identity observations outside roster | 50 | 0 |
| Coordinate pairs in event groups | 0 | 398,965 |
| Recorded substitutions per match | 0 | 1.392 |
| Explicit skips per match | 0 | 18.922 |
| Order warnings per match | 13.214 | 0.501 |
| Carry warnings per match | 4.538 | 0.423 |
| Structural pass and no sampled replay exception | 10 | 440 |

Missing and ambiguous rows are not zeros. The table counts only mapped slots for the player comparison. Before 2021, substitutions and explicit skips are absent from this representation. Historical order gaps can be real changes, unrecorded actions or parser errors. It would be unsafe to infer that old teams never skipped batters. The coordinate field in the match archive begins in 2021 and covers all 1,351 recent games by presence. Separate position files were inventoried only. The announcement agreement does not imply matching official hit or runner credits. See the [earlier detailed reconciliation](../data-integrity.md).

The modern replay screen requires four regulation period scores. The two special continuation fixtures in 2023 fail that check by design. They remain in the frozen forecasts. The 2024 lower playoff phase also remains in H00. The historical comparison changes only pre-2021 data.

### Selection risk

Among 3,058 phase-labelled older fixtures, 2,863 passed the initial structural screen. Of 186 score disagreements, 163 involved regulation alone, two involved both regulation and the contest, four involved the extra inning alone and 17 involved the contest alone. One additional game had a winner discrepancy despite matching scores, and eight had incomplete lineup checks. Applying recent rules to old data can create apparent discrepancies.

| Older cohort | N | Regulation runs | Home wins | Contest |
|---|---:|---:|---:|---:|
| Retained before appearance extraction | 2,863 | 13.23 | 56.9% | 10.1% |
| Screened out | 195 | 15.11 | 62.1% | 16.9% |

The rejected group averaged 1.87 more runs. Requiring no replay warnings would select only ten older games averaging 9.8 runs. Keep warnings in the analysis and test more permissive inclusion separately. No historical outcomes are used to screen the evaluation fixtures.

The first run surfaced a pandas aggregation issue when nullable booleans were mixed with integer zero. The revised script converts counts to integers before aggregating and distinguishes legacy copies from within-phase duplicates. Only the completed rerun is authoritative.

### Appearance extraction

The 2021 overlap reproduced all 32,890 baseline appearance rows across 229 matches on period, inning, turn, appearance, starting and ending state, runs, slot, batter, usability and team identities. Twenty-two of the 2,863 additional historical candidates produced unsupported appearance records. All 22 had unknown lineup warnings, including 19 games in 2020, one in 2018 and two in 2014. The retained set has 2,841 games, 427,395 appearances and 425,279 usable rows after excluding censored endings. These are training candidates only. All 900 evaluation fixtures remain unchanged.
