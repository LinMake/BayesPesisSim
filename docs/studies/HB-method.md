# Hierarchical advancement experiment

## Scope and information boundary

Only the recorded first-to-second success probability with a lone runner at first changes. [The opportunity design](advancement-design.md) defines the label. Unknown tags remain outside the binary loss. The match simulator generates its own opportunities. Observed states and batting slots are used to look up forecasts for event scoring only. No actual runner, final score or substitute identity enters the pregame grid.

Every player starts with a zero-mean normal deviation around the estimated population log odds for outs, lineup role and home status. Population evidence decays with a 730-day half-life. The first historical block uses probability 0.5. Later blocks clip population probabilities to [0.001, 0.999]. Each historical outcome updates skills relative to its own pre-block difficulty. The previous Beta model pooled raw batter counts toward the current context. HB1 changes both the likelihood treatment and the way memory works, so its contrast measures the whole replacement.

## Approximation and choices

Effects add on the logit scale. Within a group the standard deviation is shared. The prior scale is estimated by rolling validation, an empirical Bayes approximation. The online filter retains a mean and variance per ID. With fitted probability p, total active variance V and outcome y, the mean update for an effect with variance v is

    v (y − p) / (1 + V p (1 − p))

The variance decreases by v² p (1 − p) / (1 + V p (1 − p)). This is a local Gaussian update with diagonal covariance. It discards posterior correlations, especially relevant when a pitcher repeatedly plays behind the same defense. The approximate marginal forecast divides the linear predictor by sqrt(1 + π V / 8) before applying the logistic function. The simulator uses this probability directly. It does not sample a persistent joint skill draw for each simulated game.

Forecasts precede every observation in their weekly block. Observations then update sequentially in archive order, so the approximation can be order sensitive. Between blocks a mean retains 2^(−days/1825) times its old value. HB4 adds a multiplier per calendar year crossed. Variance reverts toward the group prior variance with the squared retention factor. The same retention applies to every active effect. Thus HB4 tests extra winter regression on top of elapsed time.

## Sequential comparisons

Each row adds one component to the preceding specification. The 2013–22 development folds exclude unavailable 2015. Select the first setting within one paired annual standard error of the lowest event loss. Each component is exercised even if weak, and the preceding model is its no-change control. Settings are frozen before four rolling evaluation seasons. Historical observations from earlier blocks remain available for updates.

| Stage | Addition | Grid | Selected | Development loss |
|---|---|---|---:|---:|
| HB1 | Context-adjusted batter | 0.1, 0.2, 0.35, 0.5 | 0.2 | 0.649424 |
| HB2 | Opposing pitcher | 0.05, 0.1, 0.2 | 0.1 | 0.646874 |
| HB3 | Opposing team defense | 0.025, 0.05, 0.1 | 0.05 | 0.646600 |
| HB4 | Winter retention | 0.95, 0.8, 0.6 | 0.8 | 0.646554 |
| HB5 | Batter deviation for each out count | 0.05, 0.1, 0.2 | 0.05 | 0.646505 |

HB5 shares a general batting effect across three out-count skills. This is a first multidimensional test within one type of advance. Other bases and runner skills need additional validated labels and simulated runner identities.

## Reproduction

After [the earlier studies](../research-runbook.md) use the same interpreter and output root. Run these commands from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pesisresearch.hierarchy
python -c "from pesisresearch.hierarchy import *; event_study.run(['H00','B4_730_1825_500',*NAMES],1000,9137,'HBrep',forecast,2005)"
python -m pesisresearch.hierarchy_report
```

The first run uses seed 42. Each run adds the forecast year to its seed. A second simulation changes the random draws only. Date-clustered intervals reflect realized forecast differences. They do not correct for multiple comparisons, parameter uncertainty, or repeated use of these four seasons. Two seeds are a sensitivity check, not independent seasons.
