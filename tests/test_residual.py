"""Contract tests for the prior-season slot correction."""
import unittest
import tempfile
from pathlib import Path
from scipy.special import expit
from experiments import residual, workflow
import numpy as np
import pandas as pd
from experiments.residual import corrected, residual_shift as shift


class ResidualShiftContract(unittest.TestCase):
    def test_zero_and_calibrated(self):
        for cell in ((0,0.,0), (15,15.,30), (10,10.,10), (0,0.,90)):
            self.assertEqual(shift(*cell), 0.)

    def test_expected_is_a_sum(self):
        self.assertAlmostEqual(shift(2, sum([.2,.9,.5]), 3), .4/8.25)
        self.assertAlmostEqual(shift(18, 12., 30), .4)

    def test_symmetry(self):
        self.assertAlmostEqual(shift(2, 4.7, 11), -shift(9, 6.3, 11))

    def test_extreme_bound(self):
        for n in (1, 30, 100000):
            for w in (0, n):
                x = shift(w, n-w, n)
                self.assertLess(abs(x), 4.)
                self.assertAlmostEqual(abs(x), 4.*n/(n+30.))

    def test_shrinkage(self):
        self.assertLess(shift(3, 1.5, 3), shift(30, 15., 30))
        self.assertLess(shift(30, 15., 30, strength=60.), shift(30, 15., 30))
        self.assertAlmostEqual(shift(30, 15., 30), 1.)

    def test_base_preserved_for_new_role(self):
        # General adjustment remains present when the role correction is zero.
        base, general = -.7, .35
        execution = 1/(1+np.exp(-(base+general)))
        candidate = 1/(1+np.exp(-(base+general+shift(0,0.,0))))
        self.assertEqual(candidate, execution)
        self.assertNotEqual(candidate, 1/(1+np.exp(-base)))

    def test_vector_alignment_no_mutation(self):
        arrays = (np.array([0,2,7]),np.array([0.,2.5,6.]),np.array([0,4,9]))
        originals = [v.copy() for v in arrays]
        np.testing.assert_allclose(shift(*arrays), [0.,-2./34,4./39])
        for before, after in zip(originals, arrays):
            np.testing.assert_array_equal(before, after)

    def test_invalid_counts(self):
        for cell in ((-1,0.,3), (4,3.,3), (0,1.,0), (0,-.01,2), (0,0.,-1),
                     (1,0.,1.5), (.5,0.,2), (1,np.nan,1), (np.inf,0.,2), (1,1.,np.inf),
                     (1,2.1,2), (np.array([1,1]),np.array([1]),np.array([1,1]))):
            with self.subTest(cell=cell), self.assertRaises((ValueError,TypeError)):
                shift(*cell)

    def test_invalid_strength(self):
        for value in (0., -1., np.nan, np.inf, [30.]):
            with self.subTest(value=value), self.assertRaises((ValueError,TypeError)):
                shift(1,.5,2,strength=value)


class CenteringTests(unittest.TestCase):
    def setUp(self):
        self.past = pd.DataFrame(dict(
            year=[2022]*4, batter=[1]*4, mask=[2,2,2,3], role_slot=[1,1,2,1],
            Execution=[.5]*4, tag=[1,1,0,1]))
        self.target = self.past.assign(year=2023)

    def test_weighted_center_and_unseen(self):
        new = self.target.iloc[:1].assign(role_slot=3)
        f = corrected(self.past, pd.concat([self.target,new]))
        self.assertAlmostEqual(f.change.iloc[:3].sum(),0.)
        self.assertGreater(f.Residual.iloc[0],.5)
        self.assertLess(f.Residual.iloc[2],.5)
        np.testing.assert_array_equal(f.Residual.iloc[3:],f.Execution.iloc[3:])

    def test_reject_future(self):
        with self.assertRaises(ValueError):
            corrected(self.target,self.target)

    def test_no_outcome_leak(self):
        a = corrected(self.past,self.target)
        b = corrected(self.past,self.target.assign(tag=0))
        np.testing.assert_array_equal(a.Residual,b.Residual)

    def test_forward_folds(self):
        rows = [dict(year=y, date=y, game_id=y, batter=1, mask=2, slot=s,
                     tag=int(s==1), has_tag=True)
                for y in range(2021,2027) for s in [1,2,10,11,12]]
        def model(frame, outcome, train):
            self.assertLess(frame[train].year.max(),frame[~train].year.min())
            return np.full(len(frame),.5),np.full(len(frame),.55)
        with tempfile.TemporaryDirectory() as tmp:
            lab=Path(tmp)
            (lab/"player_context").mkdir()
            pd.DataFrame([dict(year=y,metric="tag",batter=1,mask=2,mean=.1,size=5*(y-2021))
                          for y in range(2023,2027)]).to_csv(lab/"player_context/split_effects.csv",index=False)
            f=residual.forward_predictions(dict(d=pd.DataFrame(rows),model=model),lab)
        self.assertEqual(len(f),20)
        self.assertEqual(set(f.role_slot),{1,2,10})
        self.assertEqual(set(f.year),set(range(2023,2027)))
        np.testing.assert_allclose(f.Execution,expit(.1))
        self.assertTrue((f[f.slot==1].Residual>f[f.slot==1].Execution).all())

    def test_publication_schema(self):
        sizes = [93636,22717,23934,23617,23368,12879,31346,41642]
        groups = ["all","2023","2024","2025","2026","role_new","role_few","role_established"]
        rows = [dict(metric="Residual",year=k,n=str(n),games="100",base="0.5",plus="0.5",
                     delta="0",lo="0",hi="0",brier_base="0.2",brier_plus="0.2",reference=ref,
                     strength="30",adjusted=str(4 if k=="all" else 0 if k=="role_new" else 2 if k.startswith("role_") else 1))
                for k,n in zip(groups,sizes) for ref in residual.REFS]
        self.assertEqual(workflow.validate_partial(rows,True)["reference"],"Execution")
        next(r for r in rows if r["year"]=="role_new")["adjusted"]="1"
        with self.assertRaises(ValueError):
            workflow.validate_partial(rows,True)
