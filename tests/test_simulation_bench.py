import contextlib
import io
import json
import unittest

import numpy as np
from pesisresearch.conditional import choose
from pesisresearch.simulation_bench import (
    choose_candidate,
    edge_cases,
    lookup,
    main,
    synthetic_queries,
    synthetic_tables,
    turn_batch,
    turn_fixture,
)

ONE_BELOW = np.nextafter(1.0, 0.0)


def both(intercept, slope, q, u):
    """Scalar baseline and candidate for one row."""
    return choose(intercept, slope, q, u), choose_candidate(intercept, slope, q, u)


def right_sided(cdf, u):
    """Reference for monotone rows: first knot above u, clamped to the last bin."""
    return int(np.searchsorted(cdf[:-1], u, side="right"))


class CandidateEquivalenceTests(unittest.TestCase):
    def test_random_mixtures_match_exactly(self):
        for seed in range(4):
            intercept, slope, _ = synthetic_tables(seed, rows=97)
            for pattern in ("repeated", "scattered"):
                rows, q, u = synthetic_queries(seed + 10, 5000, 97, pattern)
                np.testing.assert_array_equal(
                    lookup(intercept, slope, q, u, rows),
                    lookup(intercept, slope, q, u, rows, candidate=True),
                )

    def test_other_bin_counts_use_the_generic_depth(self):
        rng = np.random.default_rng(3)
        for bins in (1, 2, 3, 7, 64, 100, 126, 128, 129, 300):
            intercept, slope, _ = synthetic_tables(bins, rows=5, bins=bins, sparsity=0.3)
            for k in range(5):
                for u in np.concatenate([rng.random(40), intercept[k], [0.0, ONE_BELOW]]):
                    for q in (0.0, 0.4, 1.0):
                        a, b = both(intercept[k], slope[k], q, u)
                        self.assertEqual(a, b, (bins, k, q, u))

    def test_constructed_edges_match_and_are_right_sided(self):
        intercept, slope, q, u, rows = edge_cases()
        baseline = lookup(intercept, slope, q, u, rows)
        np.testing.assert_array_equal(baseline, lookup(intercept, slope, q, u, rows, candidate=True))
        # Rows 0-3 are monotone for these q, so the result is the right-sided rank.
        for i in np.flatnonzero(rows < 4):
            cdf = intercept[rows[i]] + q[i] * slope[rows[i]]
            self.assertEqual(baseline[i], right_sided(cdf, u[i]))

    def test_exact_knots_and_zero_mass_bins(self):
        mass = np.zeros(125)
        mass[[0, 10, 11, 12, 60, 124]] = [0.1, 0.2, 0.0, 0.3, 0.2, 0.2]
        cdf = mass.cumsum()
        zero = np.zeros(125)
        for u, expected in [(0.0, 0), (cdf[0], 10), (np.nextafter(cdf[0], 0), 0),
                            (cdf[10], 12), (cdf[12], 60), (cdf[60], 124), (ONE_BELOW, 124)]:
            self.assertEqual(both(cdf, zero, 0.0, u), (expected, expected), u)

    def test_q_endpoints_switch_between_conditional_cdfs(self):
        a = np.zeros(125)
        a[[3, 5]] = 0.5
        b = np.zeros(125)
        b[[3, 124]] = [-0.25, 0.25]
        intercept, slope = a.cumsum(), b.cumsum()
        # q=0: mass 0.5 at 3, 0.5 at 5. q=1: 0.25 at 3, 0.5 at 5, 0.25 at 124.
        self.assertEqual(both(intercept, slope, 0.0, 0.3), (3, 3))
        self.assertEqual(both(intercept, slope, 1.0, 0.3), (5, 5))
        self.assertEqual(both(intercept, slope, 0.0, 0.9), (5, 5))
        self.assertEqual(both(intercept, slope, 1.0, 0.9), (124, 124))
        self.assertEqual(both(intercept, slope, 1.0, 0.0), (3, 3))

    def test_all_mass_at_last_bin(self):
        cdf = np.zeros(125)
        cdf[-1] = 1.0
        for u in (0.0, 1e-300, 0.5, ONE_BELOW):
            for q in (0.0, 1.0):
                self.assertEqual(both(cdf, np.zeros(125), q, u), (124, 124))

    def test_final_cdf_just_below_one_clamps(self):
        cdf = np.linspace(1 / 125, 1.0, 125)
        cdf[-1] = cdf[-2] = np.nextafter(ONE_BELOW, 0.0)
        for u in (cdf[-1], ONE_BELOW):
            self.assertEqual(both(cdf, np.zeros(125), 0.5, u), (124, 124))
        # Even u=1 and NaN, which are invalid draws, give the same answer.
        self.assertEqual(both(cdf, np.zeros(125), 0.5, 1.0), (124, 124))
        self.assertEqual(both(cdf, np.zeros(125), 0.5, np.nan), (124, 124))

    def test_non_monotone_roundoff_follows_the_same_probes(self):
        rng = np.random.default_rng(8)
        for _ in range(200):
            row = np.sort(rng.random(125))
            swaps = rng.integers(0, 124, 10)
            row[swaps], row[swaps + 1] = row[swaps + 1], row[swaps].copy()
            for u in rng.random(20):
                self.assertEqual(*both(row, np.zeros(125), 0.0, u))

    def test_no_fused_multiply_add(self):
        # fma(q, s, -1) is -2**-60, the rounded expression is exactly 0.
        q, s = 1 - 2.0**-30, 1 + 2.0**-30
        intercept = np.full(125, -1.0)
        intercept[-1] = 1.0
        slope = np.full(125, s)
        slope[-1] = 0.0
        u = -(2.0**-61)
        self.assertTrue(u < intercept[0] + q * slope[0])
        self.assertEqual(both(intercept, slope, q, u), (0, 0))

    def test_chunks_and_immutability(self):
        intercept, slope, _ = synthetic_tables(5, rows=31)
        rows, q, u = synthetic_queries(6, 1000, 31, "repeated")
        saved = [a.copy() for a in (intercept, slope, rows, q, u)]
        expected = lookup(intercept, slope, q, u, rows)
        for chunk in (1, 3, 7, 128, 999, 1000, 5000):
            for candidate in (False, True):
                np.testing.assert_array_equal(
                    lookup(intercept, slope, q, u, rows, candidate=candidate, chunk=chunk), expected
                )
        for before, after in zip(saved, (intercept, slope, rows, q, u)):
            np.testing.assert_array_equal(before, after)

    def test_default_rows_and_invalid_inputs(self):
        intercept, slope, _ = synthetic_tables(1, rows=4)
        q, u = np.full(4, 0.5), np.array([0.0, 0.2, 0.7, ONE_BELOW])
        np.testing.assert_array_equal(
            lookup(intercept, slope, q, u), lookup(intercept, slope, q, u, np.arange(4))
        )
        self.assertEqual(len(lookup(intercept, slope, q[:0], u[:0], np.arange(0))), 0)
        with self.assertRaises(ValueError):
            lookup(intercept, slope, q[:3], u[:3])
        with self.assertRaises(ValueError):
            lookup(intercept, slope[:, :-1], q, u)
        with self.assertRaises(ValueError):
            lookup(intercept, slope, q, u, np.array([0, 1, 2, 4]))
        with self.assertRaises(ValueError):
            lookup(intercept, slope, q.astype(np.float32), u)
        with self.assertRaises(ValueError):
            lookup(intercept, slope, q, u, chunk=-1)
        with self.assertRaises(ValueError):
            synthetic_queries(0, 3, 4, "sorted")


class FixtureTests(unittest.TestCase):
    def test_synthetic_inputs_are_deterministic_cdfs(self):
        a = synthetic_tables(9, rows=20)
        b = synthetic_tables(9, rows=20)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        intercept, slope, _ = a
        for q in (0.0, 0.5, 1.0):
            cdf = intercept + q * slope
            self.assertTrue((np.diff(cdf, axis=1) > -1e-12).all())
            np.testing.assert_allclose(cdf[:, -1], 1.0, atol=1e-12)
        for x, y in zip(synthetic_queries(1, 50, 20, "repeated"),
                        synthetic_queries(1, 50, 20, "repeated")):
            np.testing.assert_array_equal(x, y)

    def test_full_turn_checksum_is_reproducible(self):
        fixture = turn_fixture(3)
        self.assertTrue((fixture["base"][..., -1] == 1.0).all())
        first, second = np.zeros((12, 3)), np.zeros((12, 3))
        a = turn_batch(40, 11, totals=first, **fixture)
        b = turn_batch(40, 11, totals=second, **fixture)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(first, second)
        self.assertGreater(first[:, 0].sum(), 0)
        self.assertTrue(0 <= a[0] and 0 <= a[1] <= 40 * 8)
        # Production geometry: every first-base row matches the candidate.
        intercept, slope = fixture["extra"][0], fixture["extra"][1]
        for r in range(4):
            for outs in range(3):
                for u in np.linspace(0, ONE_BELOW, 33):
                    self.assertEqual(*both(intercept[r, 130, outs], slope[r, 130, outs],
                                           fixture["probs"][3 * r, outs], u))


class CommandLineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main(["--smoke", "--seed", "7"])
        cls.result = json.loads(buffer.getvalue())

    def test_smoke_json_keys(self):
        r = self.result
        for key in ("versions", "os", "threads", "command", "setup_seconds", "lookups",
                    "whole_turn", "correctness", "memory_bytes", "limitations"):
            self.assertIn(key, r)
        self.assertEqual(r["command"]["seed"], 7)
        self.assertTrue(r["command"]["smoke"])
        for pattern in ("repeated", "scattered"):
            entry = r["lookups"][pattern]
            for key in ("baseline", "candidate", "speed_ratio_median", "speed_ratio_min"):
                self.assertIn(key, entry)
            self.assertEqual(len(entry["baseline"]["raw_ns"]), r["command"]["repeats"])
            self.assertTrue(entry["checksums_equal"] and entry["indices_equal"])
        self.assertTrue(all(r["correctness"][k] for k in
                            ("random_equal", "edge_equal", "chunk_invariant", "inputs_unchanged")))
        self.assertTrue(r["whole_turn"]["checksum_stable"])
        self.assertGreater(r["memory_bytes"]["table_bytes"], 0)
        self.assertNotIn("node", r["os"])


if __name__ == "__main__":
    unittest.main()
