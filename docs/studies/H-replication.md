# Replication of historical interventions

**Keep H00 as the reference.** H05 abilities merits follow-up. It improved all four years and all four seed batches on pooled match log loss, but its paired interval still includes zero, ECE worsened, and the locked strategy returned €890 against €899. Neither is a profitable account in this comparison. Historical use for individual effects is distinguishable from changing the tactics or the transition tables.

The original screen favored the combination of all old inputs by .002613 log loss. With more simulations the gain narrowed to .000292 and that model lost ground in 2024. The combined account ended at €1,128 despite this small probability difference. That is one realization with a 37.2% drawdown and a losing 2026 on a reset account. Model selection based on this return would be fragile.

Re-estimated probabilities for 900 matches from four new seeds, 3,000 trials per seed and fixture. Average each match probability before scoring or staking. Same fixtures and test outcomes as before, so this measures simulation variation only. H03 abilities was selected after observing the screen. The endpoints include the oldest eligible archive, with 2015 excluded. Fitting without earlier records reproduced the original fit to within 1e-15, including identical weekly cutoffs. The 2025 and 2026 bankroll columns use separate €1,000 accounts. Fixed policy and intervals follow [the screen](H-screen.md).

### Fresh-seed replication

Local snapshot replication_20261218T205801823244Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H00 | 0.540310 | 0.182556 | 0.79313 | 0.03015 | 0 | 109 | 1129 | 796 | 899 | 45.6% |
| H05_population | 0.540716 | 0.182652 | 0.79279 | 0.03332 | 0 | 108 | 1161 | 777 | 902 | 47.5% |
| H05_roles | 0.540408 | 0.182559 | 0.79298 | 0.02669 | 2 | 106 | 1105 | 845 | 934 | 43.1% |
| H03_abilities | 0.540000 | 0.182321 | 0.79348 | 0.03384 | 2 | 108 | 1137 | 767 | 873 | 48.3% |
| H05_abilities | 0.539292 | 0.182070 | 0.79413 | 0.03545 | 4 | 111 | 1063 | 837 | 890 | 43.4% |
| H05_combined | 0.540018 | 0.182348 | 0.79330 | 0.03140 | 3 | 106 | 1225 | 921 | 1128 | 37.2% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.50829 | 0.57850 | 0.53397 | 0.53890 | +0.000000 | Reference |
| H05_population | 0.50869 | 0.57875 | 0.53398 | 0.53989 | +0.000406 | [-0.00049, 0.00132] |
| H05_roles | 0.50823 | 0.57872 | 0.53468 | 0.53840 | +0.000098 | [-0.00077, 0.00094] |
| H03_abilities | 0.50658 | 0.57928 | 0.53321 | 0.53931 | -0.000310 | [-0.00174, 0.00118] |
| H05_abilities | 0.50583 | 0.57797 | 0.53387 | 0.53787 | -0.001018 | [-0.00258, 0.00051] |
| H05_combined | 0.50578 | 0.58142 | 0.53272 | 0.53844 | -0.000292 | [-0.00254, 0.00218] |

| Model | Event loss | Multiclass Brier | Unseen | Run loss | End loss |
|---|---:|---:|---:|---:|---:|
| H00 | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H05_population | 1.588879 | 0.679247 | 20 | 0.187449 | 0.201263 |
| H05_roles | 1.590861 | 0.680776 | 40 | 0.187295 | 0.201413 |
| H03_abilities | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H05_abilities | 1.599904 | 0.679273 | 118 | 0.187479 | 0.201574 |
| H05_combined | 1.589132 | 0.680798 | 20 | 0.187295 | 0.201416 |

Per-seed match log losses

```
seed               5142      12142     19142     26142
model
H00             0.540534  0.540294  0.540251  0.540674
H03_abilities   0.540502  0.539850  0.540443  0.539708
H05_abilities   0.539415  0.538632  0.540217  0.539401
H05_combined    0.539778  0.539962  0.540148  0.540693
H05_population  0.541031  0.541122  0.540659  0.540512
H05_roles       0.541947  0.540184  0.540529  0.539422
```
