# Advancement audit for lone runners on second and third

Both studies keep [HB3](HB-method.md) on first base. In each, exactly one additional starting base is eligible. A positive tag must belong to the runner occupying the base at the start of the appearance. A single corresponding failed credit counts as failure. Ambiguous, absent, wrong-runner and pickoff tags stay in the transition distribution as a third category. They never enter the binary likelihood. All periods with index 3 or higher are excluded from label extraction.

| Lone runner | Years | Starts | Success | Failure | Other |
|---|---|---:|---:|---:|---:|
| Second | 2005–20 except 2015 | 22,165 | 4,465 | 1,775 | 15,925 |
| Second | 2021–26 | 10,270 | 2,005 | 790 | 7,475 |
| Third | 2005–20 except 2015 | 20,914 | 1,918 | 2,296 | 16,700 |
| Third | 2021–26 | 8,756 | 893 | 937 | 6,926 |

[Yearly coverage](advance-coverage.csv) includes overlapping exclusion flags for the recent seasons. Empty historical detail means that the old decoder retained only the final category. The primary pre-2021 appearance archive excludes the legacy 2015 source. Neither study imputes it. Both historical decoders reproduced the starting runner and label on every eligible 2021 appearance, including 1,742 on second and 1,613 on third. Both use the same underlying replay. This checks implementation consistency and cannot establish unchanged recording conventions.

## Official totals and discrepancies

The [player-match audit](advance-official.csv) compares 32,399 official records during 2021–26. These totals have broader coverage than our single-runner subsets. We checked whether any batter-game with a point-stat discrepancy enters the corresponding eligible subset.

* Second-to-third recorded 38,056 reconstructed tries vs 38,055 official and 23,044 successes vs 23,043. The one additional success and try occurred in a home-run sequence with two credited events in the same group. That batter-game had no eligible second-only appearance.
* Third-base point tries and successes matched all official player records. The separate scoring and scoring-attempt statistics each had one additional reconstructed count. These fields are distinct from the point credits used for training.
* Of 2,005 recent credited successes from second, 144 did not show the runner occupying third after a recorded play. Of these, 127 occurred during appearances with runs. The remaining 17 warrant further review. The target is official credit rather than physical arrival at the end of the appearance. No failed credit showed the runner on third.
* All 893 recent credited successes from third had a run attributed to that runner. One failed credit still coincided with a team run. The runner was wounded and the batter hit a home run. A team run alone would mislabel this play.

## Scope of inference

A missing tag cannot establish whether a team intended to try. The models estimate success conditional on an identified credit. They leave the simulator's existing probability of a confirmed opportunity and the destinations within each category intact. This is especially important on third where only 1,830 of 8,756 recent starts were confirmed. Validation uses the pregame slot, although a substitute might produce the observed credit. These screens do not estimate a runner effect, attempt strategy or multi-runner interactions.

## Reproduction

After the existing history and appearance studies, run the following in the same environment and output root. Each 10,000-draw study uses up to four workers. Run sequentially to limit machine load.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -c "from pesisresearch.tag_history import main; main(2); main(3)"
python -m pesisresearch.base_audit
python -m pesisresearch.second --base 2
python -m pesisresearch.second --base 3
```

At each stage only the component under study changes. Context compares overall frequency, outs, outs plus lineup role, and adding home status. Population half-lives in days include equal weights, 3650, 1825, 1095, 730, 365, 180, 90 and 30. Next fit batter, pitcher and defending team effects in that order. Then vary individual half-life and extra winter retention. The weakest nonzero effect is still exercised when development gains are negligible. Compare the preceding stage as the zero-effect control. The one paired standard error rule uses annual event losses from 2013–22 excluding 2015. The 2023–26 labels enter only subsequent weekly updates and evaluation.

For each eligible state we verify that summing over the three credit categories recovers the original joint run and destination distribution. The frozen control samples the original CDF. Simulation seeds are reset for each match replication as in [the matched study](OS.md). Equal forecasts reuse exactly the same simulations. The first-base HB3 forecast is never refit to the new outcome.
