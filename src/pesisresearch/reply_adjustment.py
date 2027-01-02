"""Opt-in research transform of a single, unadjusted post-HB3 proposal."""
from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class Fit:
    year: int
    last_training_year: int
    slot: int
    role: int
    band: str
    baseline: float
    challenger: float
    support: int

    @classmethod
    def from_pooling(cls, row, last_training_year, strength=30):
        """Read a #45 prediction and the cutoff from its training manifest."""
        if strength not in (10, 30, 100) or (row.s, row.inning, row.turn) != (17, 3, 1):
            raise ValueError("Expected a #45 first-only fourth-reply estimate")
        return cls(row.year, last_training_year, row.slot, row.role, row.band,
                   row.baseline, row[f"reply_{strength}"], row.reply_n)


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _vector(p):
    p = np.asarray(p, dtype=float)
    if (p.shape != (125,) or not np.isfinite(p).all() or p.min() < 0
            or p.max() > 1 or abs(fsum(p)-1) > 1e-12):
        raise ValueError("Invalid joint probability vector")
    return p.copy()


def adjust(proposal, fit, *, year, period, inning, turn, s, slot, enabled=False):
    """Return a fresh vector and status. State 17 encodes two outs, first alone."""
    p = _vector(proposal)
    if enabled is not True:
        return p, "disabled"
    if (not all(map(_integer, (period, inning, turn, s)))
            or period not in (0, 1) or (inning, turn, s) != (3, 1, 17)):
        return p, "ineligible"
    if fit is None:
        return p, "missing_fit"
    if (not all(map(_integer, (year, fit.year, fit.last_training_year)))
            or not 1 <= fit.last_training_year < year <= 9999 or fit.year != year):
        raise ValueError("Require strictly prior training and matching forecast year")
    if not _integer(slot) or not 1 <= slot <= 12:
        return p, "unsupported_slot"
    band = ("1" if slot == 1 else "2-3" if slot <= 3 else "4-6" if slot <= 6
            else "7-9" if slot <= 9 else "joker")
    if (not _integer(fit.slot) or not _integer(fit.role) or fit.slot != slot
            or fit.role != (slot-1)//3 or fit.band != band):
        return p, "unsupported_role"
    if not _integer(fit.support) or fit.support <= 0:
        return p, "no_history"
    b, c = fit.baseline, fit.challenger
    if not all(v is not None and isfinite(v) and 0 < v < 1 for v in (b, c)):
        return p, "unsupported_rate"
    if b == c:
        return p, "identity"
    empty, rest = p[16], fsum(p[17:24])
    if not empty or not rest:
        return p, "no_contrast"
    # Add log odds, evaluating the smaller tail without subtracting from one.
    z = log(empty) - log(rest) + log(c) - log1p(-c) - log(b) + log1p(-b)
    tail = exp(-abs(z))
    large = (empty + rest) / (1 + tail)
    new_empty, new_rest = (large, large*tail) if z >= 0 else (large*tail, large)
    weights = (p[17:24] / rest) * new_rest
    if new_empty == 0 or np.any((p[17:24] > 0) & (weights == 0)):
        return p, "precision_limit"
    p[16], p[17:24] = new_empty, weights
    return p, "adjusted"


def cdf(proposal):
    """Right-search thresholds, with no rounding residue on trailing zeros."""
    p = _vector(proposal)
    out = np.minimum(p.cumsum(), 1.)
    out[np.flatnonzero(p)[-1]:] = 1.
    return out


def draw(thresholds, u):
    """Consume only the caller's uniform. Original thresholds preserve no-op ties."""
    a = np.asarray(thresholds, dtype=float)
    if (a.shape != (125,) or not np.isfinite(a).all() or a[0] < 0
            or (np.diff(a) < 0).any() or abs(a[-1]-1) > 1e-12 or not 0 <= u < 1):
        raise ValueError("Invalid CDF or uniform")
    return min(124, int(np.searchsorted(a, u, side="right")))


def sample(proposal, fit, u, *, original_cdf=None, **context):
    """For no-ops optionally reuse the upstream thresholds without re-summing."""
    p, status = adjust(proposal, fit, **context)
    thresholds = cdf(p)
    if original_cdf is not None and status != "adjusted":
        if not np.allclose(original_cdf, thresholds, rtol=0, atol=1e-12):
            raise ValueError("CDF does not match proposal")
        thresholds = original_cdf
    return draw(thresholds, u), status
