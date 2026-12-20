# Fourth-inning and rotation validation

**Retain the Player forecast benchmark. Use Fourth as the starting point for the next structural investigation.** Fourth removes most excessive batting opportunities without introducing the large rotation deficit. The complete rules experiment is available for comparison. No existing prediction default changed.

See [rule sources, assumptions and reproduction](stopping-method.md). Rolling Miesten Superpesis evaluation covers 900 fixtures in 2023–26 with 10,000 draws for each of six policies per fixture. All annual Player files reproduced archived predictions byte for byte. Historical observations cover the same 898 regulation fixtures as the [previous audit](structure.md). Simulated totals below are expectations rounded independently.

## Historical rule checks

Across 1,796 periods, 654 replies were unnecessary because the replying team already led. Eight more were absent in phase 2 with the second period tied and the replying team ahead by a period. No recorded reply continued after gaining a lead. One omission remains unexplained in game 106563, where the second period ended 11–1. No exception was fitted to that match. Of 629 labelled rotation candidates, 618 contained all three distinct joker slots. See [annual checks](stopping-history.csv).

## One change at a time

|Stage|Fourth halves|Fourth appearances|All appearances|Runs|
|---|---:|---:|---:|---:|
|Observed|2929|24955|122296|11103|
|Player control|3592|32579|129690|11567|
|Order reverses the opener|3592|32583|129693|11567|
|Fourth stops decided periods|2958|25940|123049|10834|
|Rotation limits batting turns|2960|23959|114342|10026|
|Clean removes embedded rotation endings|2958|24171|115459|10122|
|Playoff stops at a clinching tie|2951|24109|115397|10117|

Fourth reduces the fourth-half count error by 96%. Its aggregate appearances are close, but the first inning still has about 1,813 too few. Do not treat cancellation across innings as validation. The final playoff change removes about eight halves and leaves the match forecasts unchanged.

**Rotation is unresolved.** Even after removal of earlier rotation terminals from kernel estimation, the final policy triggers about 2,143 extra rotation stops versus 629 historical candidates. Those counters differ in definition. The size of the gap and the simultaneous deficit of 6,899 appearances warrant investigation. The final policy also generates only 909 tagged lone-third attempts versus 1,167 and 444 successes versus 557. Inspect the distribution of regular slots consumed and outs accumulated before the first two runs, stratified by empty-base skips and joker usage. Replay known half endings before fitting more player features. [Full distributions by season](stopping-structure.csv) include all 24 starting states.

## Match accuracy

|Stage|Log loss|Brier|AUC|Calibration error|Accuracy|
|---|---:|---:|---:|---:|---:|
|Player|.540188|.182467|.793497|.031827|73.22%|
|Order|.540188|.182482|.793307|.030891|73.22%|
|Fourth|.540466|.182592|.793201|.030715|73.11%|
|Rotation|.540901|.182726|.792787|.029427|73.33%|
|Clean|.540019|.182430|.793477|.023881|73.22%|
|Playoff|.540019|.182430|.793477|.023881|73.22%|

Removing embedded endings improved log loss over Rotation by .000881 (paired 95% interval for the difference −.001555 to −.000243). Relative to Player, the final change was −.000168 (−.001555 to +.001136). It improved 2023 and 2024 but worsened 2025 and 2026. Calibration error fell, with unchanged classification accuracy. No reliable overall forecast improvement is established. See [annual metrics](stopping-metrics.csv), [paired differences](stopping-pairs.csv) and [conditional event scores](stopping-events.csv).

## Bankroll

Quarter Kelly, 10% minimum expected edge and 5% maximum stake. Each annual column starts at €1,000. Continuous starts once in 2025.

|Stage|2025 €|2026 €|Continuous €|
|---|---:|---:|---:|
|Player|1119.46|792.69|887.38|
|Order|1070.39|805.08|861.75|
|Fourth|1058.42|818.67|866.50|
|Rotation|1041.22|752.38|783.40|
|Clean|1118.24|691.17|772.90|
|Playoff|1118.24|691.17|772.90|

No continuous balance exceeded the starting bankroll across 30 strategies per policy. Clean and Playoff have identical bets. Even adjustments that theoretically preserve period winners can move a simulated probability across a betting threshold through sampling variation. These results do not support selecting a staking strategy. See [betting diagnostics](stopping-reference_strategy.csv) and [all balances](stopping-balances.csv).
