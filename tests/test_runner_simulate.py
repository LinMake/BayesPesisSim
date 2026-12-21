"""Opt-in sampled runner identities on the compiled simulation path."""
import hashlib
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from pesisresearch.conditional import (
    GOLDEN,
    games,
    identity_key,
    identity_uniform,
    next_owners,
    splitmix,
    track_owners,
    turn,
)
from pesisresearch.runner_tracking import WIDTH, compile_lookup, coverage, fold_lookup
from pesisresearch.second import synchronized

FIXTURE = Path(__file__).resolve().parents[1] / "docs" / "tasks" / "runner-simulate.json"
SOURCES = ["src1", "src2", "src3"]


@njit
def reseed(seed):
    # Python-level np.random.seed does not reach the compiled generator.
    np.random.seed(seed)


def key(fixture, half):
    return np.uint64(identity_key(fixture, half))


def fit(rows, year):
    """Tiny stand-in for movement_model.fit_lookup: empirical joint assignments."""
    past = rows[(rows.year < year) & rows.valid]
    lookup = {}
    for (s, item), g in past.groupby(["s", "item"]):
        src, n = np.unique(g[SOURCES].to_numpy(np.int8), axis=0, return_counts=True)
        lookup[(int(s), int(item))] = (src, np.cumsum(n) / n.sum())
    return lookup


def entry(*rows, p=None):
    src = np.array(rows, np.int8)
    p = np.full(len(src), 1 / len(src)) if p is None else np.asarray(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    return src, cdf


def deterministic(moves, split=None):
    """Base CDFs where each state moves to one item. split: state -> (fail, success)."""
    base = np.ones((4, 261, 24, 125))
    for s, item in moves.items():
        base[:, :, s, :item] = 0
    for s, (fail, success) in (split or {}).items():
        base[:, :, s, :fail] = 0
        base[:, :, s, fail:success] = 0.5
    return base


def half(base, matchup, tracking=None, stream=0, seed=0):
    reseed(seed)
    totals = np.zeros((12, WIDTH))
    cdf = np.zeros((4, 261, 6, 125))
    rate = np.ones((4, 261, 6))
    runs, _ = turn(
        base,
        np.zeros((24, 9, 3)),
        np.ones((3, 9, 9)),
        np.zeros(12),
        0,
        0.0,
        (cdf, cdf, rate, rate),
        np.full((12, 6), -1.0),
        totals,
        4,
        False,
        False,
        0,
        -1,
        False,
        None,
        np.ones((12, 24, 125), np.float32),
        matchup,
        tracking,
        np.uint64(stream),
    )
    return runs, totals


def legal_rows(rng, s, item, k):
    """Random complete assignments that pass compile_lookup checks."""
    dest = item % 25
    rows = []
    for _ in range(k):
        pool = [4] + [c for c in (1, 2, 3) if s & (1 << (c - 1))]
        row = []
        for b in range(3):
            if dest < 24 and dest & (1 << b):
                c = pool.pop(rng.integers(len(pool))) if pool else -1
                row.append(c)
            else:
                row.append(0)
        rows.append(row)
    return entry(*rows)


class Engine:
    """Synthetic stochastic inputs for games."""

    def __init__(self, fixtures=12, seed=0):
        rng = np.random.default_rng(seed)
        base = np.empty((24, 125))
        self.items = {}
        for s in range(24):
            items = [i for i in range(125) if i % 25 < 24 and (i % 25) // 8 >= s // 8]
            chosen = rng.choice(items, 6, replace=False)
            p = np.zeros(125)
            p[chosen] = rng.dirichlet(np.ones(6)) * 0.75
            p[24] += 0.2
            p[49] += 0.05
            base[s] = np.cumsum(p)
            base[s, -1] = 1.0
            self.items[s] = list(chosen) + [24, 49]
        self.base = np.ascontiguousarray(np.broadcast_to(base, (4, 261, 24, 125)))
        k = fixtures
        cdf = np.zeros((4, 261, 6, 125))
        rate = np.ones((4, 261, 6))
        self.args = (
            np.zeros((24, 9, 3)),
            np.ones((3, 9, 9)),
            rng.normal(0, 0.1, (k, 2, 12)),
            np.tile([[0.2, 0.0], [0.1, 0.15]], (k, 1, 1)),
            np.zeros(k, np.int64),
            np.full(k, 0.5),
            (cdf, cdf, rate, rate),
            np.full((k, 2, 12, 6), -1.0),
        )
        self.skills = rng.uniform(0.5, 1.0, (k, 2, 12, 24, 125)).astype(np.float32)
        self.zero = np.zeros((k, 2, 3, 12, 13))
        lookup = {}
        for s in range(24):
            for item in self.items[s][::2]:
                lookup[(s, int(item))] = legal_rows(rng, s, int(item), 1 + int(item) % 3)
        self.tracking = compile_lookup(lookup)

    def games(self, trials, seed, ix=slice(None), matchups=None, tracking=None):
        joker, skip, theta, effects, mode, shoot, extra, probs = self.args
        return games(
            trials,
            seed,
            self.base,
            joker,
            skip,
            theta[ix],
            effects[ix],
            mode[ix],
            shoot[ix],
            extra,
            probs[ix],
            paired=True,
            target=4,
            audit=2,
            skills=self.skills[ix],
            matchups=None if matchups is None else matchups[ix],
            tracking=tracking,
        )


class RandomStreamTests(unittest.TestCase):
    def test_splitmix_reference(self):
        self.assertEqual(int(splitmix(GOLDEN)), 0xE220A8397B1DCDAF)
        twice = np.uint64(2 * int(GOLDEN) % 2**64)
        self.assertEqual(int(splitmix(twice)), 0x6E789E6AA1B965F4)

    def test_counter_stream(self):
        stream = key(100_000_123, 5)
        u = np.array([identity_uniform(stream, i) for i in range(20000)])
        self.assertTrue(((u >= 0) & (u < 1)).all())
        self.assertAlmostEqual(u.mean(), 0.5, delta=0.01)
        self.assertEqual(identity_uniform(stream, 7), u[7])
        self.assertNotEqual(key(100_000_123, 6), stream)
        self.assertNotEqual(key(100_000_124, 5), stream)


class LookupTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(json.loads(FIXTURE.read_text()))

    def test_fixture_folds(self):
        n, (index, sources, cdf) = fold_lookup(self.rows, 2023, fit)
        self.assertEqual(n, 3)
        self.assertEqual(index[:, :, 1].sum(), 4)
        start, count = index[3, 13]
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(cdf[start : start + 2], [0.5, 1.0])
        self.assertEqual(sorted(map(tuple, sources[start : start + 2])), [(4, 0, 1), (4, 0, 2)])
        self.assertEqual(index[4, 26, 1], 0)
        n, (index, _, _) = fold_lookup(self.rows, 2024, fit)
        self.assertEqual(n, 5)
        self.assertEqual(index[17, 24, 1], 1)

    def test_empty(self):
        index, sources, cdf = compile_lookup({})
        self.assertEqual((index.sum(), sources.shape, cdf.shape), (0, (0, 3), (0,)))

    def test_rejects_invalid(self):
        bad = [
            {(3, 13): (np.array([[4, 0, 2]], np.int8), np.array([0.9]))},
            {(3, 13): (np.array([[4, 1, 2]], np.int8), np.array([1.0]))},
            {(1, 13): (np.array([[4, 0, 2]], np.int8), np.array([1.0]))},
            {(3, 13): (np.array([[1, 0, 1]], np.int8), np.array([1.0]))},
            {(17, 24): (np.array([[4, 0, 0]], np.int8), np.array([1.0]))},
            {(24, 0): (np.array([[0, 0, 0]], np.int8), np.array([1.0]))},
            {(3, 13): (np.array([[4, 0, 2], [4, 0, 1]], np.int8), np.array([0.6, 0.5]))},
        ]
        for lookup in bad:
            with self.assertRaises(ValueError):
                compile_lookup(lookup)


class OwnerTests(unittest.TestCase):
    def owners(self, lookup, state, item, owners, slot=6, counter=0):
        index, sources, cdf = compile_lookup(lookup)
        result = np.empty(3, np.int64)
        owners = np.array(owners, np.int64)
        ok = track_owners(
            index, sources, cdf, state, item, slot, owners, result, key(1, 0), counter
        )
        return ok, result.tolist()

    def test_both_alternatives(self):
        index, sources, cdf = compile_lookup({(3, 13): entry([4, 0, 2], [4, 0, 1])})
        result = np.empty(3, np.int64)
        owners = np.array([5, 7, 12], np.int64)
        stream = key(100_000_000, 0)
        seen = []
        for counter in range(4000):
            track_owners(index, sources, cdf, 3, 13, 2, owners, result, stream, counter)
            seen.append(tuple(result))
        counts = pd.Series(seen).value_counts()
        self.assertEqual(set(counts.index), {(2, 12, 7), (2, 12, 5)})
        self.assertAlmostEqual(counts[(2, 12, 7)] / 4000, 0.5, delta=0.03)

    def test_scoring(self):
        lookup = {(4, 26): entry([4, 0, 0])}
        self.assertEqual(self.owners(lookup, 4, 26, [12, 12, 3]), (True, [6, 12, 12]))
        # The conservative rule clears every identity on a scoring transition.
        self.assertEqual(self.owners({}, 4, 26, [12, 12, 3]), (False, [12, 12, 12]))

    def test_unknown_source(self):
        lookup = {(3, 13): entry([4, 0, 1]), (1, 3): entry([-1, 1, 0])}
        self.assertEqual(self.owners(lookup, 3, 13, [12, 7, 12]), (True, [6, 12, 12]))
        self.assertEqual(self.owners(lookup, 1, 3, [9, 12, 12]), (True, [12, 9, 12]))

    def test_terminal_clears(self):
        lookup = {(17, 24): entry([0, 0, 0])}
        self.assertEqual(self.owners(lookup, 17, 24, [4, 12, 8]), (True, [12] * 3))
        self.assertEqual(self.owners(lookup, 7, 49, [4, 5, 8]), (False, [12] * 3))

    def test_missing_keys_match_next_owners(self):
        lookup = {(3, 13): entry([4, 0, 2])}
        for state in range(24):
            for item in range(125):
                if (state, item) == (3, 13):
                    continue
                expected = next_owners(
                    state % 8, item, 6, np.array([4, 8, 2]), np.empty(3, np.int64)
                )
                self.assertEqual(
                    self.owners(lookup, state, item, [4, 8, 2]), (False, expected.tolist())
                )


class HalfTests(unittest.TestCase):
    # Batter slots 0-3 bat in order: 0 reaches first, 1 and 2 are out while the
    # runner advances to second and third, 3 bats with a lone runner on third.
    MOVES = {0: 1, 1: 10, 10: 20, 16: 24}
    SPLIT = {20: (24, 41)}

    def setUp(self):
        self.base = deterministic(self.MOVES, self.SPLIT)
        self.matchup = np.zeros((3, 12, 13))
        # Slot 3 almost never brings slot 0 home from third. Unknown runners are neutral.
        self.matchup[2, 3, 0] = -50.0
        self.full = compile_lookup(
            {
                (0, 1): entry([4, 0, 0]),
                (1, 10): entry([0, 1, 0]),
                (10, 20): entry([0, 0, 2]),
            }
        )
        self.partial = compile_lookup({(0, 1): entry([4, 0, 0])})

    def test_known_runner_first_through_third(self):
        for seed in range(40):
            runs, t = half(self.base, self.matchup, self.full, key(seed, 0), seed)
            self.assertEqual(runs, 0)
            np.testing.assert_array_equal(t[[0, 1, 2], [122, 125, 128]], [1, 1, 1])
            np.testing.assert_array_equal(t[[0, 1, 2], [123, 126, 129]], [1, 1, 1])
            self.assertEqual(t[:, [124, 127, 130]].sum(), 0)
            self.assertEqual(t[3, 120:122].tolist(), [1, 1])
            self.assertEqual(t[:, 131].sum(), 3)
            self.assertEqual(t[:, 132].sum(), 1)

    def test_fallback_loses_runner(self):
        runs = []
        for seed in range(40):
            r, t = half(self.base, self.matchup, self.partial, key(seed, 0), seed)
            runs.append(r)
            self.assertEqual(t[1, 125:128].tolist(), [1, 0, 1])
            self.assertEqual(t[3, 120:122].tolist(), [1, 0])
            # Without tracking the conservative rule gives the same draws.
            r0, t0 = half(self.base, self.matchup, None, 0, seed)
            self.assertEqual(r0, r)
            np.testing.assert_array_equal(t0[:, :122], t[:, :122])
            self.assertEqual(t0[:, 122:].sum(), 0)
        self.assertTrue(0 < sum(runs) < 40)

    def test_zero_effects_unchanged(self):
        zero = np.zeros((3, 12, 13))
        for seed in range(40):
            r1, t1 = half(self.base, zero, self.full, key(seed, 0), seed)
            r0, t0 = half(self.base, zero, None, 0, seed)
            self.assertEqual(r1, r0)
            np.testing.assert_array_equal(t1[:, :116], t0[:, :116])


class KunnariTests(unittest.TestCase):
    """A kunnari scores the batter, who stays on third ([0, 0, 4], one run on the item)."""

    LOOKUP = {
        (0, 29): entry([0, 0, 4]),
        (3, 62): entry([0, 0, 4]),
        (1, 54): entry([0, 0, 4]),
        (4, 24): entry([0, 0, 0]),
    }
    owners = OwnerTests.owners

    def test_batter_owns_third(self):
        for state, item, before in [(0, 29, [12, 12, 12]), (3, 62, [2, 5, 12])]:
            self.assertEqual(self.owners(self.LOOKUP, state, item, before), (True, [12, 12, 6]))

    def test_runner_scores_alongside(self):
        self.assertEqual(self.owners(self.LOOKUP, 1, 54, [3, 12, 12]), (True, [12, 12, 6]))

    def test_terminal_clear(self):
        self.assertEqual(self.owners(self.LOOKUP, 4, 24, [12, 12, 6]), (True, [12] * 3))
        self.assertEqual(self.owners({}, 4, 24, [12, 12, 6]), (False, [12] * 3))

    def test_missing_keys_fall_back(self):
        cases = [(0, 29, [12, 12, 12]), (3, 62, [2, 5, 12]), (1, 54, [3, 12, 12])]
        for state, item, before in cases:
            expected = next_owners(state % 8, item, 6, np.array(before), np.empty(3, np.int64))
            self.assertEqual(expected.tolist(), [12] * 3)
            self.assertEqual(self.owners({}, state, item, before), (False, [12] * 3))


class KunnariHalfTests(unittest.TestCase):
    # Each case: deterministic moves up to a kunnari by `hitter`, then the next batter
    # faces the hitter on third. That state either ends the half (no run) or, with
    # probability 1/2, scores the runner from third (one run, two outs) before 16 -> 24.
    CASES = [
        # Slot 0 hits a kunnari from empty bases; slot 1 bats next.
        ({0: 29}, {4: (24, 41)}, {(0, 29): entry([0, 0, 4])}, 0, 1, 1),
        # Slots 0-1 load first and second; slot 2's kunnari brings home one runner
        # (the other is out) plus its own run; slot 3 bats with slot 2 on third.
        (
            {0: 1, 1: 3, 3: 62},
            {12: (24, 41)},
            {(0, 1): entry([4, 0, 0]), (1, 3): entry([4, 1, 0]), (3, 62): entry([0, 0, 4])},
            2,
            3,
            2,
        ),
        # Slot 0 on first scores alongside slot 1's kunnari; slot 2 bats next.
        (
            {0: 1, 1: 54},
            {4: (24, 41)},
            {(0, 1): entry([4, 0, 0]), (1, 54): entry([0, 0, 4])},
            1,
            2,
            2,
        ),
    ]

    def test_next_appearance_sees_hitter_on_third(self):
        for moves, split, lookup, hitter, batter, kunnari_runs in self.CASES:
            base = deterministic({**moves, 16: 24}, split)
            # Terminal clears end the half from the hitter-on-third state or after the run.
            (after,) = split
            clear = entry([0, 0, 0])
            tracking = compile_lookup({**lookup, (after, 24): clear, (16, 24): clear})
            zero = np.zeros((3, 12, 13))
            # The next batter almost never brings the hitter home. Unknown owners are neutral.
            matchup = zero.copy()
            matchup[2, batter, hitter] = -50.0
            free = 0
            for seed in range(40):
                stream = key(seed, 0)
                r, t = half(base, matchup, tracking, stream, seed)
                # The kunnari's runs come from the accepted item alone and the
                # identity update adds none; the hitter is never brought home.
                self.assertEqual(r, kunnari_runs)
                np.testing.assert_array_equal(t[hitter, 128:131], [1, 1, 0])
                self.assertEqual(t[batter, 120:122].tolist(), [1, 1])
                self.assertEqual(t[:, 132].sum(), 0)
                self.assertEqual(t[:, 131].sum(), len(lookup) + 1)
                # Identical draws with zero effects, with and without tracking.
                r1, t1 = half(base, zero, tracking, stream, seed)
                r0, t0 = half(base, zero, None, 0, seed)
                self.assertEqual(r1, r0)
                self.assertIn(r0, (kunnari_runs, kunnari_runs + 1))
                np.testing.assert_array_equal(t1[:, :116], t0[:, :116])
                self.assertEqual(t1[batter, 120:122].tolist(), [1, 1])
                self.assertEqual(t0[batter, 120:122].tolist(), [1, 0])
                # Without tracking the scoring item clears identities, so the
                # same matchup is neutral and the runner can score.
                r2, t2 = half(base, matchup, None, 0, seed)
                self.assertEqual(r2, r0)
                self.assertEqual(t2[batter, 120:122].tolist(), [1, 0])
                free += r0 - kunnari_runs
            self.assertTrue(0 < free < 40)


def digest(scores, trials):
    counts = np.rint(scores * trials).astype(np.int64)
    np.testing.assert_allclose(counts, scores * trials, atol=1e-6)
    return hashlib.sha256(counts.tobytes()).hexdigest()[:16]


class GamesTests(unittest.TestCase):
    # Integer counts from the pre-tracking engine (commit 91a2555) on Engine() inputs.
    ORIGINAL = ("0457f4682c208f54", "63cfa01630e609ce")

    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_original_engine_reproduced(self):
        e = self.engine
        for matchups, tracking in [(None, None), (e.zero, None), (e.zero, e.tracking)]:
            scores, slots = e.games(30, 7, matchups=matchups, tracking=tracking)
            self.assertEqual((digest(scores, 30), digest(slots[..., :116], 30)), self.ORIGINAL)

    def test_disabled_and_placebo_scores_identical(self):
        e = self.engine
        plain, s0 = e.games(30, 7)
        zero, s1 = e.games(30, 7, matchups=e.zero)
        tracked, s2 = e.games(30, 7, matchups=e.zero, tracking=e.tracking)
        np.testing.assert_array_equal(plain, zero)
        np.testing.assert_array_equal(plain, tracked)
        np.testing.assert_array_equal(s0[..., :116], s2[..., :116])
        np.testing.assert_array_equal(s1[..., :116], s2[..., :116])
        self.assertEqual(s2.shape[-1], WIDTH)
        t = s2.sum((0, 1, 2))
        self.assertGreater(t[131], 0)
        self.assertGreater(t[132], 0)
        for b in range(3):
            occupied, known, fallback = t[122 + 3 * b : 125 + 3 * b]
            self.assertTrue(0 <= known <= occupied and fallback <= occupied)
            self.assertLessEqual(t[117 + 2 * b], t[116 + 2 * b])
            # Sampling identifies at least as many lone runners as the conservative rule.
            self.assertGreaterEqual(t[117 + 2 * b], s1.sum((0, 1, 2))[117 + 2 * b])
        rows = coverage(s2, 2023, "Track")
        self.assertEqual([r["base"] for r in rows], [1, 2, 3])
        self.assertAlmostEqual(rows[0]["unknown"], t[122] - t[123])
        self.assertNotIn("known", coverage(s1, 2023, "Reach")[0])

    def test_tracking_requires_matchups(self):
        with self.assertRaises(ValueError):
            self.engine.games(2, 7, tracking=self.engine.tracking)

    def test_reproducible_across_chunks(self):
        e = self.engine
        effects = e.zero.copy()
        effects[:, :, :, :, :12] = np.random.default_rng(3).normal(0, 0.5, (12, 2, 3, 12, 12))
        whole = e.games(20, 100_000_000, matchups=effects, tracking=e.tracking)
        parts = [
            e.games(20, 100_000_000 + 20 * k, slice(k, k + 4), effects, e.tracking)
            for k in (0, 4, 8)
        ]
        joker, skip, theta, factor, mode, shoot, extra, probs = e.args
        split = synchronized(
            20,
            2065,
            e.base,
            joker,
            skip,
            theta,
            factor,
            mode,
            shoot,
            extra,
            probs,
            target=4,
            audit=2,
            skills=e.skills,
            matchups=effects,
            tracking=e.tracking,
        )
        for i in range(2):
            np.testing.assert_array_equal(whole[i], np.concatenate([p[i] for p in parts]))
            np.testing.assert_array_equal(whole[i], split[i])
        again = e.games(20, 100_000_000, matchups=effects, tracking=e.tracking)
        np.testing.assert_array_equal(whole[1], again[1])
        # Nonzero effects use the sampled identities.
        conservative = e.games(20, 100_000_000, matchups=effects)
        self.assertFalse(np.array_equal(whole[0], conservative[0]))


if __name__ == "__main__":
    unittest.main()
