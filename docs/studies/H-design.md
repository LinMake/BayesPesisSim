# Historical horizon experiment specification

Parent H00. Keep the 2021+ training archive intact. The four test years, actual prices, weekly update boundaries, model priors, frozen lineup, contest assumptions and bankroll policy stay fixed. H01 through H05 move the lower boundary to 2019, 2017, 2015, 2010 and 2005 respectively. A boundary is not a guarantee of observations in every year.

The primary older cohort uses one dated, phase-labelled summer record per match with raw and consolidated result agreement, complete rosters and pitchers, known clubs, and score and winner agreement. Do not select on warning counts. Hold back the unsuffixed 2015 games. Excluding games with contest disagreements could bias the sample toward less competitive games. Quantify and test that separately.

| Intervention | Changed input | Kept fixed |
|---|---|---|
| population | League prior underlying the 120 pseudo-observations per role and state | Role counts and value tilt |
| roles | Four sets of batting-role counts | League prior and value tilt |
| joker | Joker selection by situation and cursor | Skip distribution |
| skip | Empty-base order change frequencies | Joker distribution |
| expectancy | Prior-season reward and variance tables, including the value used to tilt transition probabilities | Training appearances in the ability fit |
| abilities | Add older ability observations, initialized with past-season rewards and an earliest-season burn-in | All 2021+ reward labels and simulation tables |
| combined | Apply these together | Forecast calendar, shrinkage, identities and contest estimates |

Rebuild 2021 as a positive control before using earlier observations. Reproduce the 1,000-trial H00 probabilities before interpreting any branch. Compare joint transition losses before player tilt and observed-state run and turn-ending calibration. Compare predicted scoring against realized runs with the known final-turn censoring caveat. Use pooled match log loss, paired differences, worst year, calibration and Brier. Report 30 common unfiltered strategies including the locked reference. The 2,000 cached uncertainty refits belong exclusively to the frozen model.

Screen at 1,000 trials and reassess small gains with increased simulation budgets. Report negative findings. Repeated views of the four years and multiple branches preclude a confirmatory claim. No automatic changes to the forecasting model.
