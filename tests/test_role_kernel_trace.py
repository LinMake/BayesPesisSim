import unittest

import numpy as np
import pandas as pd

from pesisresearch import role_kernel_trace as rt
from pesisresearch.conditional import first_draw


def training():
    rows = [(s, 2, 0, 24, 0) for s in range(24)]
    for s in (1, 9, 17):
        rows += [(s, 2, 0, s+2, 1), (s, 5, 0, s-1, 2), (s, 5, 0, s-1, 0)]
    rows += [(23, 2, 1, 16, 2), (23, 2, 1, 23, 2), (23, 2, 1, 24, 2),
             (17, 7, 0, 24, 0)]
    d = pd.DataFrame(rows, columns=["s", "slot", "runs", "t", "label"])
    d["year"], d["usable"], d["end"] = 2022, True, ""
    d.loc[d.index[-1], "end"] = "rotation_candidate"
    return d


def context(fit, s=17, slot=2, **kwargs):
    return rt.trace(fit, year=2023, s=s, slot=slot, **kwargs)


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = rt.fit(training(), 2023, "CleanClock")
        cls.open = rt.fit(training(), 2023, "FourthOpen")

    def test_policies(self):
        for fitted, excluded, rule in [(self.clean, 1, 6), (self.open, 0, 2)]:
            _, z = context(fitted, slot=7, j=130, q=.7)
            self.assertEqual(z.role_n.iloc[0], 1-excluded)
            self.assertEqual(z.rule.iloc[0], rule)
            self.assertEqual(z.rotation_excluded.iloc[0], excluded)
        self.assertEqual(self.clean.audit["training_rows"]+1, self.open.audit["training_rows"])

    def test_actual_cdfs(self):
        for fitted in (self.clean, self.open):
            for slot, j, q in [(2, 0, 0.), (5, 130, .72), (8, 177, 1.), (12, 260, .3)]:
                p, z = context(fitted, slot=slot, j=j, q=q, appearance=6,
                               skill=np.ones(125), delta=0.)
                self.assertLess(z.cdf_error.max(), 1e-12)
                r = (slot-1)//3
                np.testing.assert_allclose(p.ability.cumsum(), fitted.cdf[r, j, 17],
                                           atol=1e-12, rtol=0)
                cdf = p.first_only.cumsum().to_numpy()
                for u in [.01, .31, .75, .99]:
                    self.assertEqual(first_draw(fitted.extra, r, j, 2, q, u, -1.),
                                     np.searchsorted(cdf, u, side="right"))
                for col in z.stage:
                    if p[col].notna().all():
                        self.assertAlmostEqual(p[col].sum(), 1.)
                        self.assertGreaterEqual(p[col].min(), 0.)
                self.assertEqual(z.phase.iloc[0], "5-8")
                np.testing.assert_allclose(p.accepted_law, p.first_only)

    def test_role_support(self):
        p, z = context(self.clean, slot=10, j=130, q=.3)
        self.assertTrue(p.empirical.isna().all())
        self.assertEqual(z.iloc[1].status, "pool_only")
        self.assertEqual(z.iloc[1].slot_group, "joker")
        self.assertAlmostEqual(p.pooled[16], .5)
        self.assertAlmostEqual(z.iloc[1].empty_given_live, 2/3)
        a, b = [context(self.clean, slot=k, j=130, q=.3)[1].iloc[0] for k in (2, 5)]
        self.assertEqual(a.slot_group, b.slot_group)
        self.assertNotEqual(a.role, b.role)
        self.assertEqual((a.empty_given_live, b.empty_given_live), (0., 1.))

    def test_loaded_one_run(self):
        p, z = context(self.clean, s=23, j=130, q=.95, skill=np.ones(125))
        np.testing.assert_array_equal(p.ability, p.first_only)
        self.assertEqual(z.iloc[3].status, "loaded_unchanged")
        self.assertAlmostEqual(z.iloc[0].empty_given_live, .5)
        self.assertAlmostEqual(z.iloc[0].terminal, .5)
        self.assertAlmostEqual(z.iloc[0].live, .5)

    def test_no_live_mass(self):
        p, z = context(self.open, slot=7, j=130, q=-1.)
        self.assertTrue(np.isnan(z.iloc[0].empty_given_live))
        self.assertEqual(z.iloc[0].terminal, 1.)
        self.assertTrue(z.fallback.all())
        np.testing.assert_array_equal(p.first_only, p.ability)
        self.assertTrue(p.accepted_law.isna().all())

    def test_missing_context(self):
        p, z = context(self.clean, q=.5)
        self.assertTrue(p.ability.isna().all())
        self.assertEqual(z.iloc[2].status, "missing_ability")
        p, z = context(self.clean, j=130)
        self.assertEqual(z.iloc[3].status, "missing_q")
        self.assertTrue(p.first_only.isna().all())
        self.assertFalse(z.fallback.any())

    def test_missing_training_support(self):
        d = training()
        for x, reason in [(d[d.s != 17], "missing_states"),
                          (d.drop(columns="label"), "missing_labels"),
                          (d.assign(label=2), "unsupported_label")]:
            p, z = context(rt.fit(x, 2023, "CleanClock"), j=130, q=.2)
            self.assertEqual(z.iloc[3].status, reason)
            self.assertTrue(p.first_only.isna().all())

    def test_cutoff_and_censoring(self):
        d = training()
        extra = pd.concat([d.assign(year=2023, label=99), d.assign(year=2024, t=-1),
                           d.assign(usable=False, end="winning_turn")])
        history = pd.concat([extra, d], ignore_index=True)
        fitted = rt.fit(history, 2023, "CleanClock")
        np.testing.assert_array_equal(fitted.cdf, self.clean.cdf)
        np.testing.assert_array_equal(fitted.extra[0], self.clean.extra[0])
        self.assertEqual(fitted.audit["unusable"], len(d))
        self.assertEqual(fitted.audit["not_prior"], 2*len(d))

    def test_validation(self):
        self.assertEqual([rt.ability_index(x, 0.) for x in (-1, 0, 1)], [0, 130, 260])
        for bad in [dict(j=261), dict(q=1.1), dict(slot=13), dict(s=19)]:
            with self.assertRaises(ValueError):
                context(self.clean, **bad)
        with self.assertRaises(ValueError):
            rt.trace(self.clean, year=2022, s=17, slot=1)

    def test_acceptance_normalized_without_draws(self):
        skill = np.ones(125)
        skill[16] = .25
        p, z = context(self.open, j=99, q=.35, skill=skill, delta=np.log(2.))
        # In this fixture, 19 advances, while 16 and 24 do not.
        expected = p.first_only.to_numpy().copy()
        expected[16] *= .125
        expected[24] *= .5
        np.testing.assert_allclose(p.accepted_law, expected/expected.sum())
        self.assertAlmostEqual(z.iloc[-1].empty_given_live, expected[16]/(expected[16]+expected[19]))
        self.assertTrue(context(self.clean, j=99, q=.35, skill=skill)[0].accepted_law.isna().all())
        with self.assertRaises(ValueError):
            context(self.clean, j=130, q=.35, skill=np.ones(124), delta=0.)

    def test_neutral_rate_and_mixture(self):
        _, z = context(self.clean, j=161, q=0.)
        q = z.loc[z.stage.eq("first_only"), "neutral_q"].item()
        p, _ = context(self.clean, j=161, q=q)
        np.testing.assert_allclose(p.ability, p.first_only, atol=1e-14)
        a, _ = context(self.clean, j=161, q=0.)
        b, _ = context(self.clean, j=161, q=1.)
        self.assertGreater(a.first_only[16], b.first_only[16])

    def test_nonterminal_rotation_retained(self):
        d = training()
        d.loc[d.t.ne(24), "end"] = "rotation_candidate"
        fitted = rt.fit(d, 2023, "CleanClock")
        np.testing.assert_array_equal(fitted.counts, self.clean.counts)
        with self.assertRaises(ValueError):
            rt.fit(d.assign(mask=0), 2023, "CleanClock")
