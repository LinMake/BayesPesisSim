# Earlier history in the frozen simulator

**Decision after the screen.** Replicate with fresh seeds. Keep H00 unchanged. The lowest observed pooled loss came from H05 combined, .538362 versus .540975, with three better seasons. The 95% paired interval for the difference was [−.00624, +.00140]. Its 2024 loss was slightly worse and calibration error increased marginally. Picking the minimum of 35 noisy comparisons overstates evidence for a new model.

Under the fixed quarter-Kelly 10% edge and 5% cap, H05 combined ended with €1,128 and 34.3% maximum drawdown. It finished 2026 below the initial balance on a reset account. The H00 continuous account ended at €823. A positive realized return on one retrospectively selected model is weak evidence, especially when small probability changes move bets over the threshold.

See [the design](H-design.md) for what changed in each branch. The first 20 single-source variations completed before a missing unit weight interrupted the first refit. Their outputs were retained after checking the matching fixture order and H00 predictions. The corrected refit without added history reproduced all calendar cutoffs and player effects within 1e-15. All table entries below come from the completed run. H03 has a nominal lower bound of 2015. The unphased 2015 records themselves remain held out. H03 begins with actual 2016 observations.

## Why the apparent event gain needs care

Pool 123,668 held-out appearances across the four years. Adding 2005+ data only to the overall prior reduced previously unseen joint outcomes from 118 to 20. With the standard 1e-10 floor, 1,294.29 of 1,363.50 total log-score units gained came from those 118 observations (94.9%). On the 123,550 already-supported outcomes, the average log-loss reduction was .000560. Changing role counts alone instead worsened loss by .000708 on that subset. The role-only joint Brier also worsened. More extensive historical coverage helps assign probability to unusual outcomes but does not uniformly improve common events.

| Minimum assigned probability in the diagnostic | Population-only loss reduction | Reduction on already-supported outcomes |
|---|---:|---:|
| 1e-10 | .011025 | .000560 |
| 1e-6 | .003727 | .000560 |
| 1e-4 | .000959 | .000505 |

The probability floors are descriptive checks on the likelihood assigned to observed outcomes. The simulator and prices were unchanged. Event tables here are conditional on realized slots and states, before player-specific adjustments. Unchanged events for tactical or ability branches are expected. Annual results in the bankroll tables are reset balances. Better years counts strict annual log-loss wins over the first row. The 95% paired intervals use local-date resampling without selection correction.

## Selection checks

The reference for these two checks is H05 population. The 169 legacy games passing the raw score, winner and lineup checks supply 25,655 more appearances. Their team IDs are absent from the combined team map, so they enter only the team-independent league counts. Adding them barely changed event or match loss. Keep them out of the main sample pending a complete 2015 reconciliation.

The partial variant adds 15,087 usable appearances from 176 otherwise rejected games, restricted to periods with matching scores on both sides. A matching period total cannot guarantee a correct event sequence. The new event loss differs by only .000005. The match loss improved in four seasons, but the paired interval includes zero and the simulation budget is small. This is a sensitivity check, not a basis for automatically accepting incomplete games.

### Sensitivity to historical coverage

Local snapshot inclusion_20261218T205630007957Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | 0.540650 | 0.182712 | 0.79280 | 0.04621 | 0 | 112 | 1124 | 746 | 838 | 50.1% |
| legacy | 0.540671 | 0.182619 | 0.79294 | 0.03568 | 2 | 115 | 1202 | 682 | 819 | 51.2% |
| partial | 0.539574 | 0.182365 | 0.79341 | 0.03236 | 4 | 118 | 1092 | 978 | 1067 | 38.4% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| primary | 0.50723 | 0.57932 | 0.53435 | 0.54010 | +0.000000 | Reference |
| legacy | 0.50647 | 0.57983 | 0.53190 | 0.54290 | +0.000021 | [-0.00275, 0.00264] |
| partial | 0.50663 | 0.57897 | 0.53325 | 0.53781 | -0.001076 | [-0.00378, 0.00154] |

| Model | Event loss | Multiclass Brier | Unseen | Run loss | End loss |
|---|---:|---:|---:|---:|---:|
| primary | 1.588879 | 0.679247 | 20 | 0.187449 | 0.201263 |
| legacy | 1.588858 | 0.679252 | 20 | 0.187449 | 0.201264 |
| partial | 1.588874 | 0.679248 | 20 | 0.187450 | 0.201265 |

### Horizon screen, 1,000 trials

Local snapshot horizons_20261218T204557769292Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H00 | 0.540975 | 0.182809 | 0.79282 | 0.02412 | 0 | 112 | 1156 | 712 | 823 | 53.4% |
| H01_population | 0.540348 | 0.182470 | 0.79373 | 0.02536 | 3 | 116 | 1153 | 828 | 955 | 43.7% |
| H02_population | 0.538992 | 0.182028 | 0.79461 | 0.02761 | 3 | 115 | 1278 | 798 | 1019 | 47.3% |
| H03_population | 0.539878 | 0.182395 | 0.79296 | 0.02577 | 3 | 112 | 1229 | 658 | 808 | 50.7% |
| H04_population | 0.540389 | 0.182585 | 0.79338 | 0.01968 | 2 | 120 | 1328 | 796 | 1056 | 50.5% |
| H05_population | 0.540650 | 0.182712 | 0.79280 | 0.04621 | 2 | 112 | 1124 | 746 | 838 | 50.1% |
| H01_roles | 0.540146 | 0.182445 | 0.79328 | 0.02764 | 3 | 116 | 1211 | 911 | 1103 | 47.4% |
| H02_roles | 0.541523 | 0.182932 | 0.79204 | 0.02876 | 1 | 114 | 1207 | 830 | 1002 | 45.5% |
| H03_roles | 0.540029 | 0.182305 | 0.79391 | 0.03311 | 3 | 110 | 1224 | 953 | 1166 | 40.2% |
| H04_roles | 0.540936 | 0.182651 | 0.79265 | 0.02387 | 3 | 109 | 1083 | 881 | 954 | 45.2% |
| H05_roles | 0.540217 | 0.182616 | 0.79268 | 0.01801 | 2 | 113 | 976 | 925 | 903 | 40.8% |
| H01_joker | 0.541678 | 0.183195 | 0.79127 | 0.01989 | 2 | 108 | 1038 | 903 | 937 | 43.2% |
| H02_joker | 0.541251 | 0.182714 | 0.79211 | 0.03004 | 2 | 114 | 1215 | 821 | 998 | 50.2% |
| H03_joker | 0.542194 | 0.183209 | 0.79142 | 0.04437 | 0 | 107 | 1113 | 793 | 883 | 48.5% |
| H04_joker | 0.540274 | 0.182484 | 0.79288 | 0.03163 | 2 | 117 | 1021 | 796 | 812 | 44.2% |
| H05_joker | 0.540145 | 0.182512 | 0.79293 | 0.02723 | 3 | 118 | 1065 | 812 | 864 | 44.4% |
| H01_skip | 0.540417 | 0.182400 | 0.79336 | 0.01855 | 2 | 116 | 980 | 881 | 864 | 39.9% |
| H02_skip | 0.541398 | 0.182984 | 0.79217 | 0.02750 | 2 | 111 | 1082 | 815 | 882 | 48.8% |
| H03_skip | 0.541888 | 0.183079 | 0.79149 | 0.03028 | 2 | 109 | 1308 | 820 | 1072 | 46.8% |
| H04_skip | 0.540271 | 0.182532 | 0.79275 | 0.03168 | 3 | 108 | 1292 | 934 | 1207 | 41.5% |
| H05_skip | 0.541147 | 0.182790 | 0.79188 | 0.02702 | 2 | 113 | 889 | 751 | 667 | 54.1% |
| H01_expectancy | 0.541187 | 0.182767 | 0.79289 | 0.02988 | 2 | 111 | 1035 | 872 | 903 | 45.3% |
| H02_expectancy | 0.540061 | 0.182420 | 0.79342 | 0.02261 | 2 | 119 | 1109 | 706 | 783 | 49.0% |
| H03_expectancy | 0.542296 | 0.183354 | 0.79079 | 0.02255 | 1 | 105 | 1124 | 800 | 899 | 47.4% |
| H04_expectancy | 0.540999 | 0.182757 | 0.79287 | 0.02425 | 2 | 111 | 1175 | 794 | 932 | 45.3% |
| H05_expectancy | 0.541059 | 0.182772 | 0.79264 | 0.02102 | 2 | 107 | 1246 | 843 | 1051 | 40.9% |
| H01_abilities | 0.539886 | 0.182169 | 0.79369 | 0.02894 | 3 | 113 | 1024 | 787 | 806 | 45.2% |
| H02_abilities | 0.540351 | 0.182449 | 0.79294 | 0.03557 | 3 | 115 | 1134 | 810 | 919 | 46.0% |
| H03_abilities | 0.539421 | 0.182070 | 0.79408 | 0.02560 | 3 | 113 | 1191 | 802 | 955 | 45.0% |
| H04_abilities | 0.539903 | 0.182581 | 0.79290 | 0.03283 | 2 | 114 | 976 | 858 | 837 | 45.1% |
| H05_abilities | 0.540177 | 0.182323 | 0.79331 | 0.02679 | 3 | 113 | 1047 | 943 | 988 | 41.7% |
| H01_combined | 0.541314 | 0.182991 | 0.79224 | 0.03675 | 2 | 106 | 1137 | 730 | 830 | 48.7% |
| H02_combined | 0.540688 | 0.182866 | 0.79231 | 0.02379 | 2 | 113 | 1008 | 795 | 801 | 43.6% |
| H03_combined | 0.539165 | 0.182056 | 0.79426 | 0.02221 | 2 | 115 | 1106 | 747 | 827 | 47.0% |
| H04_combined | 0.538973 | 0.181843 | 0.79538 | 0.02576 | 3 | 111 | 1303 | 744 | 970 | 48.2% |
| H05_combined | 0.538362 | 0.181411 | 0.79579 | 0.02464 | 3 | 106 | 1145 | 984 | 1128 | 34.3% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.50868 | 0.58176 | 0.53285 | 0.53896 | +0.000000 | Reference |
| H01_population | 0.50673 | 0.58150 | 0.53337 | 0.53809 | -0.000628 | [-0.00301, 0.00169] |
| H02_population | 0.50522 | 0.57889 | 0.53032 | 0.53993 | -0.001983 | [-0.00438, 0.00065] |
| H03_population | 0.50803 | 0.57581 | 0.53187 | 0.54236 | -0.001097 | [-0.00363, 0.00142] |
| H04_population | 0.50901 | 0.57878 | 0.53513 | 0.53703 | -0.000586 | [-0.00326, 0.00216] |
| H05_population | 0.50723 | 0.57932 | 0.53435 | 0.54010 | -0.000325 | [-0.00300, 0.00245] |
| H01_roles | 0.50933 | 0.58066 | 0.53118 | 0.53780 | -0.000829 | [-0.00357, 0.00184] |
| H02_roles | 0.50943 | 0.58059 | 0.53516 | 0.53930 | +0.000548 | [-0.00192, 0.00318] |
| H03_roles | 0.50681 | 0.58474 | 0.52808 | 0.53875 | -0.000946 | [-0.00354, 0.00162] |
| H04_roles | 0.50787 | 0.58035 | 0.53618 | 0.53769 | -0.000039 | [-0.00285, 0.00269] |
| H05_roles | 0.50911 | 0.57862 | 0.53536 | 0.53616 | -0.000758 | [-0.00346, 0.00194] |
| H01_joker | 0.51311 | 0.58156 | 0.53475 | 0.53568 | +0.000702 | [-0.00210, 0.00366] |
| H02_joker | 0.50855 | 0.58102 | 0.53422 | 0.53957 | +0.000275 | [-0.00228, 0.00283] |
| H03_joker | 0.50938 | 0.58225 | 0.53582 | 0.53968 | +0.001219 | [-0.00128, 0.00359] |
| H04_joker | 0.50877 | 0.58038 | 0.53516 | 0.53511 | -0.000701 | [-0.00321, 0.00193] |
| H05_joker | 0.50771 | 0.57742 | 0.53694 | 0.53691 | -0.000830 | [-0.00327, 0.00166] |
| H01_skip | 0.50971 | 0.57644 | 0.53767 | 0.53629 | -0.000558 | [-0.00313, 0.00214] |
| H02_skip | 0.50614 | 0.58085 | 0.53505 | 0.54190 | +0.000423 | [-0.00213, 0.00301] |
| H03_skip | 0.51001 | 0.57969 | 0.53278 | 0.54356 | +0.000913 | [-0.00159, 0.00340] |
| H04_skip | 0.50732 | 0.57831 | 0.53753 | 0.53628 | -0.000704 | [-0.00349, 0.00214] |
| H05_skip | 0.50813 | 0.57830 | 0.53397 | 0.54266 | +0.000172 | [-0.00245, 0.00268] |
| H01_expectancy | 0.50644 | 0.58214 | 0.53138 | 0.54315 | +0.000212 | [-0.00251, 0.00300] |
| H02_expectancy | 0.50624 | 0.57895 | 0.53320 | 0.54026 | -0.000914 | [-0.00343, 0.00172] |
| H03_expectancy | 0.50622 | 0.58332 | 0.53623 | 0.54170 | +0.001321 | [-0.00123, 0.00400] |
| H04_expectancy | 0.50827 | 0.57938 | 0.53424 | 0.54052 | +0.000024 | [-0.00282, 0.00290] |
| H05_expectancy | 0.50648 | 0.58002 | 0.53408 | 0.54205 | +0.000084 | [-0.00299, 0.00331] |
| H01_abilities | 0.50511 | 0.57947 | 0.53591 | 0.53737 | -0.001089 | [-0.00396, 0.00200] |
| H02_abilities | 0.50646 | 0.57989 | 0.53584 | 0.53754 | -0.000624 | [-0.00372, 0.00258] |
| H03_abilities | 0.50548 | 0.57652 | 0.53650 | 0.53757 | -0.001554 | [-0.00470, 0.00143] |
| H04_abilities | 0.50871 | 0.57805 | 0.53533 | 0.53591 | -0.001072 | [-0.00403, 0.00206] |
| H05_abilities | 0.50625 | 0.57763 | 0.53748 | 0.53772 | -0.000798 | [-0.00355, 0.00208] |
| H01_combined | 0.50616 | 0.58174 | 0.53504 | 0.54062 | +0.000339 | [-0.00267, 0.00340] |
| H02_combined | 0.50687 | 0.57943 | 0.53356 | 0.54130 | -0.000287 | [-0.00354, 0.00295] |
| H03_combined | 0.50645 | 0.57588 | 0.53330 | 0.53950 | -0.001810 | [-0.00485, 0.00136] |
| H04_combined | 0.50257 | 0.58180 | 0.53278 | 0.53696 | -0.002002 | [-0.00510, 0.00118] |
| H05_combined | 0.50475 | 0.58184 | 0.53253 | 0.53252 | -0.002613 | [-0.00624, 0.00140] |

| Model | Event loss | Multiclass Brier | Unseen | Run loss | End loss |
|---|---:|---:|---:|---:|---:|
| H00 | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H01_population | 1.593200 | 0.679264 | 59 | 0.187473 | 0.201436 |
| H02_population | 1.590879 | 0.679271 | 38 | 0.187487 | 0.201274 |
| H03_population | 1.590143 | 0.679268 | 31 | 0.187483 | 0.201277 |
| H04_population | 1.589552 | 0.679248 | 27 | 0.187465 | 0.201259 |
| H05_population | 1.588879 | 0.679247 | 20 | 0.187449 | 0.201263 |
| H01_roles | 1.595473 | 0.679408 | 90 | 0.187371 | 0.201294 |
| H02_roles | 1.593415 | 0.679830 | 73 | 0.187387 | 0.201346 |
| H03_roles | 1.593168 | 0.680000 | 69 | 0.187376 | 0.201356 |
| H04_roles | 1.590930 | 0.680399 | 49 | 0.187323 | 0.201439 |
| H05_roles | 1.590861 | 0.680776 | 40 | 0.187295 | 0.201413 |
| H01_joker | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H02_joker | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H03_joker | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H04_joker | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H05_joker | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H01_skip | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H02_skip | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H03_skip | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H04_skip | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H05_skip | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H01_expectancy | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H02_expectancy | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H03_expectancy | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H04_expectancy | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H05_expectancy | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H01_abilities | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H02_abilities | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H03_abilities | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H04_abilities | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H05_abilities | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H01_combined | 1.592253 | 0.679432 | 59 | 0.187378 | 0.201292 |
| H02_combined | 1.589939 | 0.679874 | 38 | 0.187403 | 0.201199 |
| H03_combined | 1.589483 | 0.680045 | 31 | 0.187389 | 0.201214 |
| H04_combined | 1.588902 | 0.680426 | 27 | 0.187325 | 0.201296 |
| H05_combined | 1.589132 | 0.680798 | 20 | 0.187295 | 0.201416 |
