import unittest

import numpy as np
import pandas as pd

from pesisresearch.empty_base_kernel import attribute, reweight, walkthrough
from bayespesissim.simulation.transitions import kernel


class Kernel(unittest.TestCase):
    def test_walkthrough_and_conservation(self):
        z = attribute(walkthrough().sample(frac=1, random_state=5))
        np.testing.assert_allclose(z["empty"] + z.other_live + z.terminal, z.mass, atol=1e-14)
        for s, empirical, pooled, adjusted in [(17, .25, 30/121, 15/106),
                                               (23, .5, 60/121, 30/91)]:
            x = z[z.s.eq(s)]
            all_runs = x[x.band.eq("all")].set_index("stage")
            np.testing.assert_allclose(all_runs.mass, 1)
            np.testing.assert_allclose(all_runs["empty"].iloc[:3], [empirical, pooled, adjusted])
            self.assertAlmostEqual(all_runs.delta_empty.sum(),
                                   all_runs.loc["sampled", "empty"] - empirical)
            np.testing.assert_allclose(x[x.band.ne("all")].groupby("stage").mass.sum(), 1)

    def test_filtered_boundary(self):
        # Reproduce the retained-row shift in transitions.prepare.
        x = pd.DataFrame(dict(s=[17, 19, 16], ann=[True, False, True], half=1))
        kept = x[x.ann].copy()
        kept["t"] = kept.groupby("half").s.shift(-1).fillna(24).astype(int)
        self.assertEqual(kept.t.tolist(), [16, 24])
        train = pd.DataFrame(dict(s=np.arange(24), runs=0, t=24))
        train.loc[17, "t"] = kept.t.iloc[0]
        self.assertEqual(kernel(train)[17, 0, 16], 1)
        self.assertEqual(kernel(train)[16, 0, 16], 0)

    def test_pooling_adds_support(self):
        d = walkthrough()
        d["empirical"] = d["item"].eq(24).astype(int)
        z = attribute(d)
        pooled = z[z.band.eq("all") & z.stage.eq("pooled")]
        self.assertTrue(pooled.delta_empty.gt(0).all())

    def test_missing_and_zero(self):
        d = walkthrough().drop(columns="pooled").assign(empirical=0)
        z = attribute(d)
        self.assertTrue(z[z.stage.eq("empirical")].status.eq("zero_support").all())
        self.assertTrue(z[z.stage.eq("pooled")].status.eq("missing").all())
        self.assertTrue(z[z.stage.eq("contextual")].delta_empty.isna().all())
        self.assertTrue(z[z.s.eq(17) & z.band.eq("scoring")].empty_given_live.isna().all())

    def test_invalid_inputs(self):
        d = walkthrough()
        for bad in [d.iloc[1:], pd.concat([d, d.iloc[:1]]), d.assign(contextual=0),
                    d.assign(allowed=0), d.assign(sampled=-1), d.assign(pooled=np.inf),
                    d.assign(contextual=d.contextual.mask(d["item"].eq(16)))]:
            with self.assertRaises(ValueError):
                attribute(bad)
        d.loc[d["item"].eq(17), ["allowed", "sampled"]] = 1
        with self.assertRaises(ValueError):
            attribute(d)

    def test_reweight(self):
        p = np.ones(125)/125
        np.testing.assert_allclose(reweight(p, np.ones(125)), p)
        for bad in [np.zeros(125), -p, p[:-1], np.full(125, np.nan)]:
            with self.assertRaises(ValueError):
                reweight(p, bad)
