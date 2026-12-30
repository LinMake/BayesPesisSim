import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from pesisresearch import scoring_uncertainty as su
from pesisresearch.scoring_uncertainty import sample, gather, apply, summarize, normals


def effects():
    return pd.DataFrame(dict(
        field=["pitcher", "batter", "batter", "opp", "runner", "batter"],
        entity_id=[101, 101, 7, 3, 55, 9],
        delta=[-0.1, 0.4, -0.2, 0.05, 0.3, 0.0],
        sd=[0.2, 0.3, 0.1, 0.15, 0.25, 0.0],
    ))


def lineup():
    # Player 101 bats twice; pitcher 101 is a different person.
    return pd.DataFrame(dict(
        batter=[101, 7, 101, 9, 404],
        runner=[0, 55, np.nan, 101, 55],
        pitcher=[101, 101, 101, 101, 101],
        opp=[3, 3, 3, 3, 3],
    ))


class SampleTests(unittest.TestCase):
    def test_order_and_codes(self):
        keys, values = sample(effects(), 1, [0, 1], seed=5)
        self.assertEqual(keys, (("batter", 7), ("batter", 9), ("batter", 101),
                                ("runner", 55), ("pitcher", 101), ("opp", 3)))
        self.assertEqual(su.CODES, dict(batter=0, runner=1, pitcher=2, opp=3))
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(values.shape, (2, 6))

    def test_disabled_and_zero_scale_are_exact_map(self):
        e = effects()
        before = e.copy()
        state = np.random.get_state()
        with mock.patch.object(su, "normals", side_effect=AssertionError("RNG used")):
            for kwargs in (dict(), dict(enabled=True, scale=0.0)):
                keys, values = sample(e, 1, [3, 1], 9, **kwargs)
                expect = e.set_index(["field", "entity_id"]).delta.loc[list(keys)].to_numpy()
                np.testing.assert_array_equal(values, np.tile(expect, (2, 1)))
        pd.testing.assert_frame_equal(e, before)
        np.testing.assert_array_equal(np.random.get_state()[1], state[1])

    def test_zero_sd_column_exact(self):
        keys, values = sample(effects(), 1, range(50), 2, enabled=True)
        col = keys.index(("batter", 9))
        np.testing.assert_array_equal(values[:, col], 0.0)
        self.assertGreater(values[:, keys.index(("batter", 7))].std(), 0)

    def test_reuse_namespace_and_fixtures(self):
        keys, values = sample(effects(), 11, [4, 2], 7, enabled=True)
        g = gather(keys, values, lineup())
        np.testing.assert_array_equal(g[:, 0, 0], g[:, 2, 0])  # batter 101 reused
        np.testing.assert_array_equal(g[:, 0, 2], g[:, 1, 2])  # pitcher 101 reused
        self.assertTrue((g[:, 0, 0] != g[:, 0, 2]).all())     # batter 101 != pitcher 101
        _, other = sample(effects(), 12, [4, 2], 7, enabled=True)
        self.assertTrue((values[:, keys.index(("batter", 101))]
                         != other[:, keys.index(("batter", 101))]).all())
        _, seeded = sample(effects(), 11, [4, 2], 8, enabled=True)
        self.assertFalse(np.array_equal(values, seeded))

    def test_shuffled_draw_ids_chunks_and_unrelated_entity(self):
        ids = [5, 0, 9, 2, 7, 1]
        keys, values = sample(effects(), 3, ids, 1, enabled=True)
        order = np.argsort(ids)
        _, sorted_values = sample(effects(), 3, sorted(ids), 1, enabled=True)
        np.testing.assert_array_equal(values[order], sorted_values)
        _, a = sample(effects(), 3, ids[:2], 1, enabled=True)
        _, b = sample(effects(), 3, ids[2:], 1, enabled=True)
        np.testing.assert_array_equal(np.vstack([a, b]), values)
        with mock.patch.object(su, "BATCH", 2):
            _, small = sample(effects(), 3, ids, 1, enabled=True)
        np.testing.assert_array_equal(small, values)
        extra = pd.concat([effects(), pd.DataFrame(dict(
            field=["batter", "opp"], entity_id=[1, 99], delta=[1.0, 2.0], sd=[1.0, 1.0]))])
        k2, v2 = sample(extra.iloc[::-1], 3, ids, 1, enabled=True)
        for i, key in enumerate(keys):
            np.testing.assert_array_equal(v2[:, k2.index(key)], values[:, i])

    def test_moments(self):
        e = pd.DataFrame(dict(field=["runner"], entity_id=[1], delta=[0.2], sd=[0.3]))
        _, values = sample(e, 1, range(10_000), 2024, enabled=True)
        self.assertLess(abs(values.mean() - 0.2), 0.02)
        self.assertLess(abs(values.std(ddof=1) - 0.3), 0.02)
        _, half = sample(e, 1, range(10_000), 2024, enabled=True, scale=0.5)
        np.testing.assert_allclose(half - 0.2, 0.5 * (values - 0.2), atol=1e-15)

    def test_global_rng_untouched(self):
        np.random.seed(123)
        expected = np.random.random(3)
        np.random.seed(123)
        sample(effects(), 1, range(20), 4, enabled=True)
        np.testing.assert_array_equal(np.random.random(3), expected)

    def test_rejects_malformed(self):
        e = effects()
        bad = [
            pd.concat([e, e.iloc[[0]]]),
            e.assign(delta=[np.nan, 0, 0, 0, 0, 0]),
            e.assign(delta=[np.inf, 0, 0, 0, 0, 0]),
            e.assign(sd=[-0.1, 0, 0, 0, 0, 0]),
            e.assign(sd=[np.inf, 0, 0, 0, 0, 0]),
            e.assign(field=["catcher", "batter", "batter", "opp", "runner", "batter"]),
            e.assign(entity_id=[0, 101, 7, 3, 55, 9]),
            e.assign(entity_id=[1.5, 101, 7, 3, 55, 9]),
            e.drop(columns="sd"),
        ]
        for frame in bad:
            with self.assertRaises(ValueError):
                sample(frame, 1, [0], 1, enabled=True)
        for kwargs in (dict(seed=-1), dict(seed=1.0), dict(seed=True), dict(seed="1"),
                       dict(draw_ids=[1, 1]), dict(draw_ids=[-1]), dict(draw_ids=[0.5]),
                       dict(draw_ids=[[1]]), dict(game_id=0), dict(scale=-1.0),
                       dict(scale=np.nan), dict(scale=np.inf)):
            args = {**dict(effects=e, game_id=1, draw_ids=[0], seed=1, enabled=True), **kwargs}
            with self.assertRaises(ValueError):
                sample(**args)

    def test_empty(self):
        keys, values = sample(effects().iloc[:0], 1, [0, 1], 1, enabled=True)
        self.assertEqual(keys, ())
        self.assertEqual(values.shape, (2, 0))
        self.assertEqual(normals(1, 1, [], [0], [1]).shape, (0, 1))


class ApplyTests(unittest.TestCase):
    def test_unknowns_and_missing(self):
        keys, values = sample(effects(), 1, [0], 1)
        g = gather(keys, values, lineup())
        self.assertEqual(g[0, 4, 0], 0.0)  # unknown batter 404
        self.assertEqual(g[0, 0, 1], 0.0)  # runner id 0 = missing
        self.assertEqual(g[0, 2, 1], 0.0)  # NaN runner
        self.assertEqual(g[0, 3, 1], 0.0)  # runner 101 is unknown even though batter 101 exists
        with self.assertRaises(ValueError):
            gather(keys, values, lineup(), missing="raise")
        with self.assertRaises(ValueError):
            gather(keys, values, lineup(), missing="ignore")

    def test_hand_computed(self):
        keys, values = sample(effects(), 1, [0], 1)
        g = gather(keys, values, lineup().iloc[[0]])
        np.testing.assert_array_equal(g[0, 0], [0.4, 0.0, -0.1, 0.05])
        p = apply(0.2, g)
        hand = 1 / (1 + 4 * np.exp(-0.35))
        self.assertAlmostEqual(float(p[0, 0]), hand, places=15)

    def test_no_double_application(self):
        keys, values = sample(effects(), 1, [0], 1)
        g = gather(keys, values, lineup().iloc[[0]])
        once = apply(0.3, g)
        self.assertAlmostEqual(float(once[0, 0]), float(expit(logit(0.3) + 0.35)), places=15)
        self.assertNotAlmostEqual(float(apply(once, g)[0, 0]), float(once[0, 0]))

    def test_identity_and_endpoints(self):
        base = np.array([0.0, 0.123456789, 0.5, 1.0])
        np.testing.assert_array_equal(apply(base, np.zeros((4, 4))), base)
        out = apply(base, np.full((4, 2), 3.0))
        self.assertEqual(out[0], 0.0)
        self.assertEqual(out[3], 1.0)
        self.assertTrue((out[1:3] > base[1:3]).all())
        b = base.copy()
        apply(b, np.ones((4, 1)))
        np.testing.assert_array_equal(b, base)
        with self.assertRaises(ValueError):
            apply(1.2, [0.0])
        with self.assertRaises(ValueError):
            apply(0.5, [np.inf])


class SummaryTests(unittest.TestCase):
    def test_two_draws(self):
        s = summarize([0.2, 0.8], [[0, 1, 0, 0], [1, 1, 0, 1]])
        self.assertAlmostEqual(s["mean"], 0.5)
        self.assertAlmostEqual(s["q50"], 0.5)
        self.assertAlmostEqual(s["q05"], 0.2 + 0.05 * 0.6)
        self.assertAlmostEqual(s["q95"], 0.2 + 0.95 * 0.6)
        self.assertAlmostEqual(s["between_var"], 0.18)
        self.assertAlmostEqual(s["within_mc_var"], (0.25 / 4 + 0.25 / 4) / 2)
        self.assertIn("simulation summary", s["label"])

    def test_single_draw_and_single_replication(self):
        s = summarize([0.4], [[1, 0, 1]])
        self.assertTrue(np.isnan(s["between_var"]))
        self.assertEqual((s["q05"], s["q50"], s["q95"]), (0.4, 0.4, 0.4))
        s = summarize([0.4, 0.6], [[1], [0]])
        self.assertTrue(np.isnan(s["within_mc_var"]))

    def test_rejects(self):
        for p, y in (([0.5], [[2]]), ([0.5, 0.5], [[1]]), ([1.5], [[1]]), ([], []),
                     ([0.5], [1, 0]), ([np.nan], [[1]])):
            with self.assertRaises(ValueError):
                summarize(p, y)


BIG = 2 ** 53


class IdentifierTests(unittest.TestCase):
    """Regression tests for review of 279ec1c8: IDs are parsed exactly, never via float."""

    def big_effects(self):
        return pd.DataFrame(dict(field=["batter", "batter", "batter"],
                                 entity_id=[BIG, BIG + 1, 2 ** 63 - 1],
                                 delta=[0.1, -0.7, 0.25], sd=[0.0, 0.0, 0.0]))

    def test_adjacent_large_ids_keep_their_own_deltas(self):
        keys, values = sample(self.big_effects(), 1, [0], 1)
        self.assertEqual(keys, (("batter", BIG), ("batter", BIG + 1), ("batter", 2 ** 63 - 1)))
        self.assertTrue(all(type(k[1]) is int for k in keys))
        ids = [BIG + 1, BIG, 2 ** 63 - 1]
        for column in (pd.Series(ids, dtype=np.int64), pd.Series(ids, dtype=np.uint64),
                       pd.Series(ids, dtype=object), pd.Series(ids, dtype="Int64"),
                       pd.Series([str(i) for i in ids], dtype=object)):
            for missing in ("zero", "raise"):
                g = gather(keys, values, pd.DataFrame(dict(batter=column)), ["batter"], missing)
                np.testing.assert_array_equal(g[0, :, 0], [-0.7, 0.1, 0.25])
        # Object-dtype effect IDs are exact too.
        e = self.big_effects().assign(entity_id=pd.Series([BIG, BIG + 1, 2 ** 63 - 1],
                                                          dtype=object))
        self.assertEqual(sample(e, 1, [0], 1)[0], keys)
        # Keyed normals see the exact IDs, so adjacent large IDs get different draws.
        _, drawn = sample(self.big_effects().assign(sd=1.0), 1, range(5), 1, enabled=True)
        self.assertTrue((drawn[:, 0] != drawn[:, 1]).all())

    def test_fractional_query_is_rejected_not_truncated(self):
        keys, values = sample(pd.DataFrame(dict(field=["batter"], entity_id=[1],
                                                delta=[0.4], sd=[0.0])), 1, [0], 1)
        for missing in ("zero", "raise"):
            with self.assertRaises(ValueError):
                gather(keys, values, pd.DataFrame(dict(batter=[1.9])), ["batter"], missing)
        # An exact integral float (e.g. an int column upcast by NaN) is still accepted.
        g = gather(keys, values, pd.DataFrame(dict(batter=[1.0, np.nan])), ["batter"])
        np.testing.assert_array_equal(g[0, :, 0], [0.4, 0.0])

    def test_true_missing_and_zero_sentinel(self):
        keys, values = sample(effects(), 1, [0], 1)
        columns = (pd.Series([101, pd.NA, 0, 7], dtype="Int64"),
                   pd.Series([101, None, 0, 7], dtype=object),
                   pd.Series([101, np.nan, 0, 7], dtype=object),
                   pd.Series([101.0, np.nan, 0.0, 7.0]),
                   pd.Series([101, pd.NA, np.int64(0), "7"], dtype=object))
        for column in columns:
            for missing in ("zero", "raise"):  # missing IDs never raise
                g = gather(keys, values, pd.DataFrame(dict(batter=column)), ["batter"], missing)
                np.testing.assert_array_equal(g[0, :, 0], [0.4, 0.0, 0.0, -0.2])

    def test_invalid_ids_raise_under_both_policies(self):
        keys, values = sample(effects(), 1, [0], 1)
        bad = [pd.Series([True]), pd.Series([np.bool_(False)], dtype=object),
               pd.Series(["abc"]), pd.Series(["1.5"]), pd.Series([""]), pd.Series(["-7"]),
               pd.Series([-1]), pd.Series([2 ** 63], dtype=object),
               pd.Series([2 ** 64 - 1], dtype=np.uint64), pd.Series([np.inf]),
               pd.Series([float(BIG)]), pd.Series([1.9]), pd.Series([(1,)], dtype=object)]
        for column in bad:
            for missing in ("zero", "raise"):
                with self.subTest(column=column.tolist(), missing=missing):
                    with self.assertRaises(ValueError):
                        gather(keys, values, pd.DataFrame(dict(batter=column)),
                               ["batter"], missing)

    def test_valid_unknown_follows_policy(self):
        keys, values = sample(effects(), 1, [0], 1)
        for column in (pd.Series([404]), pd.Series([404], dtype="Int64"),
                       pd.Series(["404"]), pd.Series([BIG + 1], dtype=np.int64)):
            rows = pd.DataFrame(dict(batter=column))
            np.testing.assert_array_equal(gather(keys, values, rows, ["batter"]), 0.0)
            with self.assertRaisesRegex(ValueError, "Unknown batter"):
                gather(keys, values, rows, ["batter"], missing="raise")

    def test_gather_validates_keys_and_columns(self):
        values = np.zeros((1, 2))
        rows = pd.DataFrame(dict(batter=[1]))
        for keys in ((("batter", 1), ("batter", 1)), (("batter", 1), ("catcher", 2)),
                     (("batter", 1), ("batter", 0)), (("batter", 1), ("batter", 1.5)),
                     (("batter", 1), ("batter", True))):
            with self.assertRaises(ValueError):
                gather(keys, values, rows, ["batter"])
        with self.assertRaises(ValueError):
            gather((("batter", 1),), values[:, :1], rows, ["runner"])

    def test_table_uses_the_same_parser(self):
        e = effects()
        for ids in ([True, 101, 7, 3, 55, 9], ["abc", 101, 7, 3, 55, 9],
                    [pd.NA, 101, 7, 3, 55, 9], [2 ** 63, 101, 7, 3, 55, 9],
                    [1.9, 101, 7, 3, 55, 9], [None, 101, 7, 3, 55, 9],
                    [-5, 101, 7, 3, 55, 9]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                su.table(e.assign(entity_id=pd.Series(ids, dtype=object)))
        with self.assertRaises(ValueError):
            su.table(e.assign(entity_id=pd.Series([pd.NA, 101, 7, 3, 55, 9], dtype="Int64")))
        ok = su.table(e.assign(entity_id=pd.Series(["101", 101, 7, 3, 55, 9], dtype=object)))
        self.assertEqual(ok.entity_id.dtype, np.int64)
        self.assertEqual(su.table(e.assign(entity_id=e.entity_id.astype("Int64"))
                                  ).entity_id.tolist(), su.table(e).entity_id.tolist())


def toy_match(p_score, match_seed, reps):
    """Synthetic fixture: home wins if it scores on more of 8 Bernoulli turns."""
    rng = np.random.default_rng(match_seed)
    u = rng.random((reps, 2, 8))
    home = (u[:, 0] < p_score).sum(1)
    away = (u[:, 1] < 0.3).sum(1)
    return (home > away).astype(int)


class UncertaintyReviewTests(unittest.TestCase):
    def test_draw_ids_validated_before_coercion(self):
        for ids in ([False, 2], [1, True], [np.uint64(2**63 - 1), -1],
                    np.array([1.0, 2.0]), [1, pd.NA]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                sample(effects(), 1, ids, 1, True)
        ids = [2**53, 2**53 + 1, 2**63 - 1]
        _, v = sample(effects(), 1, ids, 1, True)
        self.assertFalse(np.array_equal(v[0], v[1]))
        _, shuffled = sample(effects(), 1, pd.array(ids[::-1], dtype="Int64"), 1, True)
        np.testing.assert_array_equal(v[::-1], shuffled)

    def test_hash_endpoints_are_finite(self):
        # Force the two extreme uint64 hash values, including the top midpoint
        # that used to round to u=1 and yield an infinite normal.
        for value in (0, 2**64 - 1):
            with mock.patch.object(su, "_mix", side_effect=lambda h, x: np.full(
                    np.broadcast_shapes(np.shape(h), np.shape(x)), np.uint64(value))):
                z = normals(1, 1, [0], [0], [1])
            self.assertTrue(np.isfinite(z).all())
            self.assertEqual(np.sign(z.item()), -1 if value == 0 else 1)

    def test_public_normals_rejects_bad_keys_or_batch(self):
        for codes, ids, batch in [([0], [1, 2], 1), ([4], [1], 1), ([-1], [1], 1),
                                  ([True], [1], 1), ([0], [0], 1), ([0], [1.5], 1),
                                  ([0], [1], 0), ([0], [1], 1.5), ([0], [1], True)]:
            with self.subTest(codes=codes, ids=ids, batch=batch), self.assertRaises(ValueError):
                normals(1, 1, [0], codes, ids, batch=batch)

    def test_duplicate_fields_and_columns_rejected(self):
        keys = (("batter", 1),)
        rows = pd.DataFrame(dict(batter=[1]))
        for fields in (["batter", "batter"], iter(["batter", "batter"])):
            with self.assertRaisesRegex(ValueError, "Duplicate requested fields"):
                gather(keys, [[.4]], rows, fields)
        with self.assertRaises(ValueError):
            gather(keys, [[.4]], pd.concat([rows, rows], axis=1), ["batter"])
        with self.assertRaises(ValueError):
            sample(pd.concat([effects(), effects()[["delta"]]], axis=1), 1, [0], 1)

    def test_low_precision_ids_never_alias(self):
        keys = (("batter", 2**24),)
        for column in (pd.Series([2**24+1], dtype=np.float32),
                       pd.Series([np.float32(2**24+1)], dtype=object),
                       pd.Series([2**24+1], dtype="Float32")):
            with self.assertRaises(ValueError):
                gather(keys, [[.4]], pd.DataFrame(dict(batter=column)), ["batter"])
            e = pd.DataFrame(dict(field=["batter"], entity_id=column, delta=[.4], sd=[0.]))
            with self.assertRaises(ValueError):
                sample(e, 1, [0], 1)
        g = gather(keys, [[.4]], pd.DataFrame(dict(batter=pd.Series([pd.NA, 0], dtype="Float32"))),
                   ["batter"])
        np.testing.assert_array_equal(g, 0.)

    def test_nonfinite_samples_and_accidental_activation_rejected(self):
        e = effects().assign(sd=1e308)
        with self.assertRaisesRegex(ValueError, "Scaled SD"):
            sample(e, 1, [0], 1, enabled=True, scale=10.)
        with mock.patch.object(su, "normals", return_value=np.full((1, len(e)), 2.0)):
            with self.assertRaisesRegex(ValueError, "Sampled increments"):
                sample(e, 1, [0], 1, enabled=True)
        for scale in ("1", True, [1]):
            with self.assertRaises(ValueError):
                sample(e, 1, [0], 1, scale=scale)
        with self.assertRaises(ValueError):
            sample(e, 1, [0], 1, enabled="False")
        with self.assertRaises(ValueError):
            gather((("batter", 1),), [[np.inf]], pd.DataFrame(dict(batter=[1])), ["batter"])
        # Disabled and scale zero still preserve finite MAP values even if SD is huge.
        _, a = sample(e, 1, [0], 1)
        _, b = sample(e, 1, [0], 1, enabled=True, scale=0.)
        np.testing.assert_array_equal(a, b)

    def test_complex_numbers_and_malformed_fields_rejected(self):
        for column in ("delta", "sd"):
            with self.assertRaises(ValueError):
                sample(effects().assign(**{column: 1+2j}), 1, [0], 1)
        with self.assertRaises(ValueError):
            sample(effects().assign(field=[None, "bad", "batter", "opp", "runner", "batter"]),
                   1, [0], 1)
        with self.assertRaises(ValueError):
            apply(.5, [1+2j])
        with self.assertRaises(ValueError):
            apply(.5+2j, [0])
        with self.assertRaises(ValueError):
            apply(.5, 0)
        with self.assertRaises(ValueError):
            gather((("batter", 1),), [[.4+2j]], pd.DataFrame(dict(batter=[1])), ["batter"])
        with self.assertRaises(ValueError):
            summarize([.5], [[1+2j, 0]])
        with self.assertRaises(ValueError):
            summarize([.5+2j], [[1, 0]])


class PairedExampleTests(unittest.TestCase):
    def test_paired_map_versus_uncertainty(self):
        e = pd.DataFrame(dict(field=["batter", "pitcher"], entity_id=[101, 101],
                              delta=[0.3, -0.1], sd=[0.4, 0.2]))
        row = pd.DataFrame(dict(batter=[101], runner=[0], pitcher=[101], opp=[0]))
        draws, reps = range(40), 200
        match_seeds = [1000 + d for d in draws]  # identical in both arms
        arms = {}
        for name, enabled in (("map", False), ("uncertainty", True)):
            keys, values = sample(e, 77, draws, seed=42, enabled=enabled)
            p = apply(0.3, gather(keys, values, row))[:, 0]
            wins = np.array([toy_match(pi, s, reps) for pi, s in zip(p, match_seeds)])
            arms[name] = summarize(wins.mean(1), wins)
        self.assertEqual(arms["map"]["n_draws"], 40)
        self.assertGreater(arms["uncertainty"]["between_var"], arms["map"]["between_var"])
        # Rerunning gives byte-identical results (fixed match and draw seeds).
        keys, values = sample(e, 77, draws, seed=42, enabled=True)
        p = apply(0.3, gather(keys, values, row))[:, 0]
        wins = np.array([toy_match(pi, s, reps) for pi, s in zip(p, match_seeds)])
        self.assertEqual(summarize(wins.mean(1), wins), arms["uncertainty"])


if __name__ == "__main__":
    unittest.main()
