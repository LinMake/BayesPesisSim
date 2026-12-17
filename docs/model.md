# From events to a forecast

## Replay and inclusion

The raw reader keeps native IDs for match-level reconciliation. Each event group can contain several actions. The replay applies movements in order and checks the result against the feed snapshot. A discrepancy is retained before resynchronization. The audit separately recovers credits from administrative groups. The frozen model intentionally uses its original feature pipeline so improvements can be measured. See the [audit](data-integrity.md) before interpreting player fields.

## Run expectancy

In simulation/transitions.py the state index is eight times the out count plus a three-bit mask for occupied first, second and third base. State 24 ends a half. Each joint transition specifies both the runs scored and the next state. For transient transition matrix $Q$ and expected immediate rewards $r$ the expected future runs satisfy

$$
(I-Q)V=r.
$$

A play from $s$ to $t$ scoring $k$ runs changes expected production by $k+V(t)-V(s)$. Setting $V(24)=0$ accounts for the end of the half. The initial year is a warm-up. Tables used to predict a season use prior years. The terminal play of a winning turn is censored because no subsequent state is observed.

## Bayesian effects

bayesian/posterior.py jointly estimates a common intercept, home advantage, attacking and defending club effects, opposing pitcher, individual batters, season and a home-club proxy for the park. Independent zero-centered Gaussian priors shrink sparse effects. Greater precision means more shrinkage. Columns are scaled by the prior standard deviation. A historical observation aged $d$ days receives weight $2^{-d/h}$ for half-life $h$.

For scaled design matrix $X$, run-value residuals $u$, conditional variances $v$ and weights $w$, the Gaussian approximation uses precision $I+X^T diag(wv)X$ and score $X^T(wu)$. A Cholesky solve gives posterior means and projected covariance. The update excludes the entire current seven-day block. Earlier games in that block therefore cannot leak into forecasts. Starting lineup exposures are estimated from 2021 and 2022. Retain the 2021 start and a first prediction year of 2023 or later for this baseline.

## Forecast variants

- simulation/markov.py tilts the empirical state kernel by run value, then solves for the distribution of runs until absorption. Four half-innings per side determine the period distribution. The point estimate uses the weekly posterior means.
- simulation/joint.py integrates correlated team effects with Gaussian quadrature, interpolating a grid of match probabilities.
- simulation/batting_roles.py samples a shared pair of team effects per trial and individual batting effects by slot. Previous seasons supply smoothed role kernels for slots 1–3, 4–6, 7–9 and jokers. The cursor persists between half-innings and resets for each period. A used joker cannot be selected again during the same turn. This approximates tactics. Full turns can overstate actual scoring opportunities when games end early.

The empirical kernel and managerial policy are fixed within a forecast. This is a partially Bayesian model. The league data are small and individual effects can overlap with club quality.

## Evaluation and uncertainty

The forecast table includes outcomes for scoring only. Use log loss, Brier score and calibration by season. Compare all variants on identical fixtures. The external comparator is optional. Repeated examination of 2025–2026 makes later experiments exploratory.

bayesian/uncertainty.py draws a positive exponential weight for each historical game, refits the weekly model and reruns the batting-role simulator. All appearances in one game share its weight. For support $q$, use the lower $1-q$ quantile for the home probability and one minus the upper $q$ quantile for away. These bounds need not add to one. They quantify sensitivity to the training sample and include Monte Carlo noise. They do not measure the probability of making money.

## Optional bankroll analysis

For probability $p$ and decimal price $o$, expected net return is $po-1$. Fractional Kelly stakes a proportion $f(po-1)/(o-1)$ when the edge clears the configured threshold. Apply the per-match cap and use the same opening balance for all games on a date. Scale total exposure down to 100% if needed. The ledger reports annual resets and a continuous account. The separate market pooling function updates a Beta prior on the simulator share in log odds after each date.

Set support to [0] in betting.yaml for a quick unfiltered run. To test resumability, start with a small number of bootstrap_draws, then increase that number with all other settings unchanged.
