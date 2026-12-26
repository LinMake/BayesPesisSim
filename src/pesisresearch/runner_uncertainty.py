"""Experimental M3a runner uncertainty adapter; no changes to conditional.games.

A group of R complete matches uses one fixture-keyed player sample. Rule 0's
paired engine resets both match RNG and runner identity seed between matches,
so calling it on consecutive subranges of the original seed schedule is valid.
Do not use this adapter for rotation rules with rep-dependent opening order.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import scoring_uncertainty as unc


@dataclass(frozen=True)
class Plan:
    game_ids: tuple
    draw_ids: tuple
    inner: int
    stream: int
    seed: int
    active: bool
    scale: float
    map_odds: np.ndarray
    odds: np.ndarray  # fixture, outer draw, side, owner
    known_slots: np.ndarray

    @property
    def trials(self):
        return len(self.draw_ids) * self.inner


def prepare(effects, game_ids, lineup_ids, *, outer=100, inner=100, stream=0,
            seed=842, enabled=False, scale=1.0):
    """Gather total sampled runner logit effects into the existing exp(-delta) lookup.

    Only M3a's runner field is permitted. ID 0/missing/unfitted maps to neutral
    odds, as does owner 12. Fixture order is not changed. The same player uses
    the same sampled value even if repeated in a lineup or on both sides.
    """
    outer = unc._integer(outer, "outer", positive=True)
    inner = unc._integer(inner, "inner", positive=True)
    stream = unc._integer(stream, "stream")
    seed = unc._integer(seed, "uncertainty seed")
    scale = unc._scale(scale)
    if stream >= 4 or outer * inner > 10_000_000:
        raise ValueError("Invalid stream or simulation budget")
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("enabled must be boolean")
    games = tuple(map(int, unc._integer_vector(game_ids, "game_id", positive=True)))
    if not games or len(set(games)) != len(games):
        raise ValueError("Game IDs must be nonempty and distinct")
    if len(games) * outer * inner > 10_000_000:
        raise ValueError("Fixture schedule exceeds the annual seed range")
    ids = np.asarray(lineup_ids, dtype=object)
    if ids.shape != (len(games), 2, 12):
        raise ValueError("Lineups must have shape (fixtures, 2, 12)")
    # Reject low precision IDs before object conversion erases their dtype.
    original = np.asarray(lineup_ids)
    if original.dtype.kind == "f" and original.dtype.itemsize < 8:
        if np.any(np.isfinite(original) & (original != 0)):
            raise ValueError("Low-precision lineup IDs")
    frame = unc.table(effects)
    if not frame.field.eq("runner").all():
        raise ValueError("Only runner effects are permitted in M3a-U")
    active = bool(enabled and scale != 0)
    draws = tuple(range(stream * outer, (stream + 1) * outer))
    map_odds = np.ones((len(games), 2, 13))
    odds = np.ones((len(games), outer, 2, 13))
    known = np.zeros((len(games), 2), dtype=np.int64)
    for k, game in enumerate(games):
        flat = [unc._entity_id(v, "lineup runner") for v in ids[k].flat]
        present = {v for v in flat if v}
        subset = frame[frame.entity_id.isin(present)]
        known[k] = np.isin(np.array(flat, dtype=object), subset.entity_id.to_numpy()).reshape(2, 12).sum(1)
        query = pd.DataFrame({"runner": pd.Series(flat, dtype=object)})
        keys, values = unc.sample(subset, game, draws, seed, enabled=active, scale=scale)
        _, mean = unc.sample(subset, game, [0], seed)
        base_delta = unc.gather(keys, mean, query, ["runner"]).reshape(2, 12)
        sampled = unc.gather(keys, values, query, ["runner"]).reshape(outer, 2, 12)
        with np.errstate(over="ignore", under="ignore"):
            map_odds[k, :, :12] = np.exp(-base_delta)
            odds[k, :, :, :12] = np.exp(-sampled)
    if not np.isfinite(odds).all() or (odds <= 0).any() or not np.isfinite(map_odds).all() or (map_odds <= 0).any():
        raise ValueError("Runner odds multipliers must be finite and positive")
    for a in (map_odds, odds, known):
        a.setflags(write=False)
    return Plan(games, draws, inner, stream, seed, active, scale, map_odds, odds, known)


def conditional_summary(probabilities, inner):
    """Row means and variance decomposition, using binary win counts, not raw paths.

    Within-row sample variance / R is p*(1-p)/(R-1). The between-row sample
    variance is noisy and includes inner Monte Carlo variance.
    """
    inner = unc._integer(inner, "inner", positive=True)
    p = unc._real_array(probabilities, "conditional probabilities")
    if p.ndim != 2 or not p.shape[1] or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected finite fixture-by-draw probabilities")
    if not np.allclose(p * inner, np.rint(p * inner), rtol=0, atol=1e-8):
        raise ValueError("Probabilities must represent integer binary win counts")
    q = np.quantile(p, unc.QUANTILES, axis=1)
    between = p.var(axis=1, ddof=1) if p.shape[1] > 1 else np.full(len(p), np.nan)
    within = (p * (1 - p)).mean(axis=1) / (inner - 1) if inner > 1 else np.full(len(p), np.nan)
    return pd.DataFrame(dict(n_draws=p.shape[1], n_inner=inner, mean=p.mean(axis=1),
                             q05=q[0], q50=q[1], q95=q[2], between_var=between,
                             within_mc_var=within, excess_var=np.maximum(0, between - within)))


def simulate(plan, trials, seed, base, joker, skip, theta, factor, mode, shoot, extra,
             weights, *, target=4, offset=0, choices=None, audit=2, skills=None,
             matchups=None, tracking=None, finish=None, batter_rates=None, runner_odds=None,
             map_diagnostics=False, workers=4, _games=None, _synchronized=None):
    """Adapter for finish_study.synchronized's M3a keyword subset.

    Returns (scores, slots, fixture-by-outer conditional win probabilities or
    None). Disabled/scale-zero always returns the original static MAP call's
    arrays. Optional MAP diagnostics perform an EXTRA grouped replay and check
    score equality and counters to floating accumulation tolerance.
    """
    if not isinstance(map_diagnostics, (bool, np.bool_)):
        raise ValueError("map_diagnostics must be boolean")
    trials = unc._integer(trials, "trials", positive=True)
    seed = unc._integer(seed, "simulation seed")
    offset = unc._integer(offset, "match offset")
    workers = unc._integer(workers, "workers", positive=True)
    year = seed - 42
    n = len(plan.game_ids)
    if trials != plan.trials or not 2023 <= year <= 2026 or offset != plan.stream * 40_000_000:
        raise ValueError("Expected original paired match seed schedule and trial stride")
    if target != 4 or audit != 2 or finish is None or skills is None or matchups is None or tracking is None:
        raise ValueError("Only the paired M3a TrackRun2 branch is supported")
    for name, a in (("theta", theta), ("factor", factor), ("mode", mode), ("shoot", shoot),
                    ("weights", weights), ("skills", skills), ("matchups", matchups),
                    ("choices", choices), ("batter_rates", batter_rates)):
        if a is not None and len(a) != n:
            raise ValueError(f"{name} fixture count differs from plan")
    if runner_odds is None or not np.array_equal(runner_odds, plan.map_odds):
        raise ValueError("The plan MAP does not reproduce the supplied parent runner odds")
    if _games is None:
        from .conditional import games as _games
    if _synchronized is None:
        from .second import synchronized as _synchronized

    parent = None
    if not plan.active:
        parent = _synchronized(
            trials, seed, base, joker, skip, theta, factor, mode, shoot, extra, weights,
            target=target, offset=offset, choices=choices, audit=audit, skills=skills,
            matchups=matchups, tracking=tracking, finish=finish, batter_rates=batter_rates,
            runner_odds=runner_odds,
        )
        if not map_diagnostics:
            return (*parent, None)

    first = 100_000_000 + offset + (year - 2023) * 10_000_000
    d, r = len(plan.draw_ids), plan.inner

    def fixture(k):
        ix = slice(k, k + 1)
        wins = np.empty(d)
        score_sum = slot_sum = None
        for draw in range(d):
            # In rule 0, resetting the seed per completed match and the identity
            # key from seed + rep are invariant to splitting here.
            score, slot = _games(
                r, first + k * trials + draw * r, base, joker, skip, theta[ix], factor[ix],
                mode[ix], shoot[ix], extra, weights[ix], paired=True, target=4,
                choices=None if choices is None else choices[ix], audit=2, skills=skills[ix],
                matchups=matchups[ix], tracking=tracking, finish=finish,
                batter_rates=None if batter_rates is None else batter_rates[ix],
                runner_odds=plan.odds[k:k + 1, draw],
            )
            # All five score columns are integer counts before division in games.
            counts = np.rint(score * r)
            if not np.allclose(score * r, counts, rtol=0, atol=1e-8):
                raise ValueError("Unexpected nonintegral score counts")
            wins[draw] = score[0, 0]
            if score_sum is None:
                score_sum, slot_sum = counts.copy(), slot * r
            else:
                score_sum += counts
                slot_sum += slot * r
        return score_sum / trials, slot_sum / trials, wins

    # Compile/warm first fixture before running concurrent calls.
    results = [fixture(0)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results.extend(pool.map(fixture, range(1, n)))
    scores = np.concatenate([s for s, _, _ in results], axis=0)
    slots = np.concatenate([t for _, t, _ in results], axis=0)
    conditional = np.stack([p for _, _, p in results])
    if parent is not None:
        np.testing.assert_array_equal(scores, parent[0])
        np.testing.assert_allclose(slots, parent[1], rtol=1e-11, atol=1e-10)
        # Exact inactive return, including floating counters accumulated in the
        # parent order. Do not silently substitute the grouped counters.
        return (*parent, conditional)
    return scores, slots, conditional
