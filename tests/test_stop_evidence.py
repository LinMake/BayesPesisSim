import itertools
import unittest

import numpy as np
import pandas as pd

from pesisresearch import reply_destinations as parent
from pesisresearch.stop_evidence import KEY, bounds, prepare, samples
from test_reply_destinations import example


def fixture():
    rows, panel = example()
    evidence = rows.loc[rows.verified_win.eq(1) & rows.source.eq("observed"), KEY].copy()
    evidence["certificate"] = "win"
    return rows.drop(columns="verified_win"), panel, evidence


class Evidence(unittest.TestCase):
    def test_alignment_and_proxies(self):
        d, f, e = fixture()
        d["target_reached"] = d.appearance.eq(7)
        a, _ = prepare(d, f, e)
        self.assertEqual((a.win.sum(), a.unknown.sum(), a.missing.sum()), (1, 1, 1))
        self.assertEqual((a.target_proxy.sum(), a.winning_code.sum()), (2, 2))
        a, _ = prepare(d, f)
        self.assertEqual((a.win.sum(), a.ambiguous.sum(), a.missing.sum()), (0, 2, 2))
        a, _ = prepare(d, f, e.assign(certificate="unknown"))
        self.assertEqual((a.unknown.sum(), a.missing.sum()), (2, 1))

    def test_conflict_and_nonwin(self):
        d, f, e = fixture()
        x = e.assign(certificate="nonwin")
        self.assertEqual(prepare(d, f, x)[0].conflict.sum(), 1)
        d["end"] = "three_outs"
        a, _ = prepare(d, f, e)
        self.assertTrue((a.win & a.terminal_code).any())
        self.assertEqual(prepare(d, f, x)[0].nonwin.sum(), 1)
        d["margin"] -= 2
        a, _ = prepare(d, f, e)
        self.assertEqual((a.conflict.sum(), a.ambiguous.sum()), (1, 0))

    def test_invalid_evidence(self):
        d, f, e = fixture()
        for bad in [pd.concat([e, e]), e.assign(appearance=6), e.assign(source="unknown"),
                    e.assign(certificate="target"), e.assign(period=1), e.assign(draw=3)]:
            with self.assertRaises(ValueError):
                prepare(d, f, bad)
        with self.assertRaises(ValueError):
            prepare(d.assign(verified_win=1), f, e)

    def test_shuffled_periods_and_predecessors(self):
        d, f, e = fixture()
        d = pd.concat([d, d.assign(period=1)])
        a, _ = prepare(d, f, e)
        b, _ = prepare(d.sample(frac=1, random_state=5), f, e)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual((a.stop.sum(), a.win.sum(), a.from19.sum()), (4, 1, 4))
        d.iloc[1, d.columns.get_loc("margin")] = 7
        with self.assertRaises(ValueError):
            prepare(d, f)

    def test_parent_parity_and_quarantine(self):
        d, f, e = fixture()
        d.loc[d.appearance.isin([5, 6]), "slot"] = 10
        a, _ = prepare(d, f, e)
        b, _ = parent.prepare(d, f)
        for (mode, x), (_, _, y) in zip(samples(a), (r for r in parent.samples(b) if r[1]=="full")):
            self.assertEqual(len(x), len(y))
            self.assertEqual(x.stop.sum(), y.stop.sum())
            self.assertEqual(x.excluded.sum(), y.destination.eq("excluded").sum())
            for s, dest in [(17, 19), (19, 23), (23, 23)]:
                self.assertEqual(x[x.s == s].link.sum(),
                                 y[y.s == s].destination.eq("state_" + str(dest)).sum())
            if mode == "eligible":
                self.assertEqual(x.excluded.sum(), 2)

    def test_sharp_exhaustive(self):
        for fixed in range(5):
            for hits in range(fixed+1):
                for unknown in range(5):
                    rates = [hits/(fixed+sum(bits))
                             for bits in itertools.product([0, 1], repeat=unknown)
                             if fixed+sum(bits)]
                    lo, hi = bounds(hits, fixed, unknown)
                    if rates:
                        self.assertEqual((lo, hi), (min(rates), max(rates)))
                    else:
                        self.assertTrue(np.isnan(lo) and np.isnan(hi))
