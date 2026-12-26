"""Synthetic adapter tests; compiled integration additionally needs pinned dependencies."""
import importlib.util
import unittest

import numpy as np
import pandas as pd

from pesisresearch.runner_uncertainty import prepare, simulate, conditional_summary
from pesisresearch.scoring_uncertainty import summarize


def effects():
    return pd.DataFrame(dict(field=["runner", "runner"], entity_id=[101, 2**53 + 1],
                             delta=[.2, -.3], sd=[.4, .2]))


def lineups(n=2):
    ids = np.full((n, 2, 12), 101, dtype=np.int64)
    ids[:, 1, :6] = 2**53 + 1
    ids[:, 1, 6:] = 999
    ids[:, 0, 0] = 0
    return ids


def plan(**kw):
    return prepare(effects(), [17, 91], lineups(), outer=3, inner=7, **kw)


def mock_engine(trials, seed, base, joker, skip, theta, factor, mode, shoot, extra, weights,
                runner_odds, **kw):
    """Integer outcomes keyed on exact seed and fixture; no simulator claim."""
    scores, counters = [], []
    for k in range(len(theta)):
        # Each match has its own RNG as in the paired engine.
        u = np.array([np.random.default_rng(seed + k * trials + r).random() for r in range(trials)])
        p = 1 / (1 + runner_odds[k, 0, 1])
        wins = (u < p).sum()
        scores.append([wins, wins * 2, trials - wins, 0, 0])
        counters.append(np.full((2, 12, 140), wins))
    return np.array(scores) / trials, np.array(counters) / trials


def mock_sync(trials, seed, *args, offset, **kwargs):
    return mock_engine(trials, 100_000_000 + offset + (seed - 42 - 2023) * 10_000_000,
                       *args, **kwargs)


def run(p, **kw):
    n = len(p.game_ids)
    args = (None, None, None, np.zeros((n, 2, 12)), np.zeros((n, 2, 2)),
            np.ones(n), np.ones(n), None, np.zeros((n, 2, 12, 6)))
    return simulate(p, p.trials, 2065, *args, offset=p.stream * 40_000_000,
                    skills=np.ones(n), matchups=np.ones(n), tracking=(),
                    finish=(), runner_odds=p.map_odds, _games=mock_engine,
                    _synchronized=mock_sync, **kw)


class PlanTests(unittest.TestCase):
    def test_map_and_unknown_owner(self):
        p = plan(enabled=False)
        self.assertFalse(p.active)
        np.testing.assert_array_equal(p.map_odds[:, 0, 1:], np.tile(
            np.r_[np.full(11, np.exp(-.2)), 1.], (2, 1)))
        np.testing.assert_array_equal(p.odds[..., 12], 1)
        np.testing.assert_array_equal(p.odds[:, :, 1, 6:12], 1)
        np.testing.assert_array_equal(p.known_slots, [[11, 6], [11, 6]])
        np.testing.assert_array_equal(p.odds, np.broadcast_to(p.map_odds[:, None], p.odds.shape))

    def test_same_id_shared_and_keyed_by_fixture(self):
        p = plan(enabled=True, stream=2)
        q = prepare(effects().iloc[::-1], [91, 17], lineups()[::-1],
                    outer=3, inner=7, stream=2, enabled=True)
        self.assertEqual(p.draw_ids, (6, 7, 8))
        np.testing.assert_array_equal(p.odds, q.odds[::-1])
        np.testing.assert_array_equal(p.odds[:, :, 0, 1], p.odds[:, :, 0, 11])
        self.assertFalse(np.array_equal(p.odds[0], p.odds[1]))
        self.assertFalse(np.array_equal(p.odds, plan(enabled=True).odds))
        np.testing.assert_allclose(np.log(plan(enabled=True, scale=.5).odds),
                                   (np.log(plan(enabled=True).odds) +
                                    np.log(plan().odds)) / 2, atol=1e-15)

    def test_invalid_activation_fields_ids_and_shape(self):
        for kw in (dict(enabled=1), dict(scale=np.nan), dict(stream=4), dict(seed=True)):
            with self.assertRaises(ValueError):
                plan(**kw)
        for ids in ([17, 17], [17, True]):
            with self.assertRaises(ValueError):
                prepare(effects(), ids, lineups())
        with self.assertRaises(ValueError):
            prepare(effects().assign(field="batter"), [17, 91], lineups())
        with self.assertRaises(ValueError):
            prepare(effects(), [17, 91], lineups().astype(np.float32))
        with self.assertRaises(ValueError):
            prepare(effects(), [17, 91], lineups()[:, :, :11])

    def test_overflow_rejected(self):
        with self.assertRaises(ValueError):
            prepare(effects().assign(delta=1000.), [17, 91], lineups())


class AdapterTests(unittest.TestCase):
    def test_disabled_returns_static_exactly(self):
        a = run(plan())
        b = run(plan(enabled=True, scale=0))
        c = run(plan(), map_diagnostics=True)
        for i in (0, 1):
            np.testing.assert_array_equal(a[i], b[i])
            np.testing.assert_array_equal(a[i], c[i])
        self.assertIsNone(a[2])
        np.testing.assert_allclose(c[2].mean(1), c[0][:, 0])

    def test_grouped_seed_windows_and_reproducibility(self):
        p = plan(enabled=True, stream=3)
        scores, slots, prob = run(p, workers=1)
        for a, b in zip((scores, slots, prob), run(p, workers=4)):
            np.testing.assert_array_equal(a, b)
        first = 100_000_000 + 3 * 40_000_000
        for k in range(2):
            for d in range(3):
                u = [np.random.default_rng(first + k*21 + d*7 + j).random() for j in range(7)]
                expect = np.mean(np.array(u) < 1 / (1 + p.odds[k, d, 0, 1]))
                self.assertEqual(prob[k, d], expect)
        np.testing.assert_allclose(scores[:, 0], prob.mean(1))

    def test_map_across_original_ten_fixture_chunk_boundary(self):
        p = prepare(effects(), list(range(1, 13)), lineups(12), outer=3, inner=7, stream=2)
        off = run(p)
        replay = run(p, map_diagnostics=True)
        for a, b in zip(off[:2], replay[:2]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(replay[2].mean(1), off[0][:, 0])

    def test_wrong_parent_or_seed_rejected(self):
        p = plan()
        args = (None, None, None, np.zeros((2, 2, 12)), np.zeros((2, 2, 2)),
                np.ones(2), np.ones(2), None, np.zeros((2, 2, 12, 6)))
        for trials, offset, odds in ((20, 0, p.map_odds), (21, 1, p.map_odds),
                                     (21, 0, np.ones_like(p.map_odds))):
            with self.assertRaises(ValueError):
                simulate(p, trials, 2065, *args, offset=offset, skills=np.ones(2),
                         matchups=np.ones(2), tracking=(), finish=(), runner_odds=odds,
                         _games=mock_engine, _synchronized=mock_sync)

    def test_variance_matches_binary_matrix(self):
        y = np.array([[0, 0, 1], [1, 1, 0], [1, 1, 1]])
        p = y.mean(1)
        expected = summarize(p, y)
        got = conditional_summary(p[None], 3).iloc[0]
        for k in ("mean", "q05", "q50", "q95", "between_var", "within_mc_var"):
            self.assertAlmostEqual(expected[k], got[k])
        self.assertTrue(np.isnan(conditional_summary([[1]], 1).between_var.iloc[0]))
        with self.assertRaises(ValueError):
            conditional_summary([[.1]], 3)


@unittest.skipUnless(importlib.util.find_spec("numba") and importlib.util.find_spec("tqdm"),
                     "requires the pinned compiled engine dependencies")
class CompiledTests(unittest.TestCase):
    def test_real_m3a_grouped_map_and_uncertainty(self):
        from test_finish_study import MatchTests
        from pesisresearch.second import synchronized
        MatchTests.setUpClass()
        m = MatchTests()
        kwargs = dict(target=4, audit=2, skills=m.skill, matchups=m.matches,
                      tracking=m.tracking, finish=(m.shares, np.full((12, 3), .5)))
        p = plan()
        static = synchronized(p.trials, 2065, *m.args, runner_odds=p.map_odds, **kwargs)
        off = simulate(p, p.trials, 2065, *m.args, runner_odds=p.map_odds,
                       map_diagnostics=True, **kwargs)
        for x, y in zip(static, off[:2]):
            np.testing.assert_array_equal(x, y)
        active = plan(enabled=True)
        a = simulate(active, active.trials, 2065, *m.args, runner_odds=p.map_odds, **kwargs)
        b = simulate(active, active.trials, 2065, *m.args, runner_odds=p.map_odds, **kwargs)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_allclose(a[0][:, 0], a[2].mean(1))
        np.testing.assert_allclose(a[1][..., 133], off[1][..., 133])
