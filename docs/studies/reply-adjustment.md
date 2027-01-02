# Experimental fourth-reply proposal adjustment

Offline only, disabled by default. This option uses #45 reply-only estimates.
It does not select a model, activate a simulator path or consume a random
number. Private validation and any activation decision remain separate.

## Synthetic reproduction

From the repository root in Git Bash with project dependencies installed

```bash
export PYTHONPATH=src:tests
python -m unittest test_reply_adjustment test_joint_reply test_reply_pooling test_role_kernel_trace
python - <<'PY'
from test_reply_adjustment import integration, CTX, a
kernel, proposal, fit = integration()
p, status = a.adjust(proposal, fit, enabled=True, **CTX)
u = (proposal[16] + p[16]) / 2
print(status, proposal[16], p[16])
print(a.draw(a.cdf(proposal), u), a.draw(a.cdf(p), u))
PY
```

The example uses the #43 first_only proposal at ability index 130 and
HB3 rate 0.7 with a #45 CleanClock fit. The chosen uniform deliberately
crosses the changed boundary (16 to 19). This is a mechanics check only.

## Inputs and safeguards

Use Fit.from_pooling(row, last_training_year, strength=30) on a #45
prediction for the same forecast year, rotation policy and one-based
batting slot. Pass the maximum season from the actual training subset,
excluding the held-out and later seasons. The adapter checks this metadata
but cannot verify its provenance. Retain the fit manifest separately.
Only baseline, reply strength (10, 30 or 100), support and context metadata
are needed. Never derive rates from held-out labels or accepted draws.

Convert a simulator slot index to slot=index+1. Role is index//3, with
bands 1, 2–3, 4–6, 7–9 and joker (10–12). Periods 0 and 1 are regulation.
Only inning 3, turn 1, state 17 qualify. The state already encodes two outs
and first alone. Pass a finite nonnegative 125-vector summing to one within
1e-12, indexed by 25 times runs plus destination. Terminal 24 does not
identify a recorded third out.

Only explicit enabled=True opts in. Disabled, ineligible, identity, missing
fit, unsupported slot or role, absent history, unavailable or boundary rates,
missing context contrast and numerical underflow return unchanged values
with a status. Invalid vectors and inconsistent training years raise errors.

## Placement and invariants

1. Build the actual proposal **after** ability and HB3, including applicable
   rate, opportunity, partition or base-fallback logic. Never modify the
   upstream rate and also adjust its output.
2. Apply once to the original vector. For baseline b and challenger c,
   multiply the context odds p[16] / sum(p[17:24]) by
   (c / (1-c)) / (b / (1-b)). Preserve the sum over 16–23 and split the
   remaining nonempty mass in its original proportions. All other bins,
   including every terminal and scoring item, remain unchanged. No new
   destination can appear.
3. Build the CDF once and reuse it for each proposal attempt in this
   context **before** rejection sampling. Use draw(thresholds, u) with the
   existing uniform for that attempt. Right search skips flat segments and
   selects the next item at an exact threshold. For no-op parity retain the
   upstream draw routine or pass its exact thresholds to sample via
   original_cdf. Reconstructing from differences may move ties by rounding.
   sample expects the original proposal, never a previously adjusted one.
4. Keep acceptance rules unchanged. Accepted mass is proportional to the
   proposal times item-specific acceptance. Its normalization can change
   terminal and scoring shares even when the proposal preserves them.
   Rejection counts and subsequent random streams can therefore diverge
   with the option enabled. No replay or match-level effect is established.
