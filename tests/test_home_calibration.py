import unittest

import numpy as np
import pandas as pd

from pesisresearch import home_calibration as hc


def example():
    dates = pd.to_datetime(["2023-06-01", "2024-06-01", "2024-06-02",
                            "2024-06-02", "2024-06-03", "2024-06-04"])
    rows = []
    for i,day in enumerate(dates):
        for model in hc.MODELS:
            for stream in range(4):
                p = [0.,1.,.35,.65,.25+.1*stream,.5][i]
                rows.append(dict(game_id=i, year=day.year, day=day,
                                 cutoff_day=day-pd.Timedelta(days=int(i==4)),
                                 result=[1,0,1,0,1,1][i], stream=stream,
                                 model=model, probability=p))
    return pd.DataFrame(rows)


def rolling(f):
    d,p = hc._panel(f)
    return hc._rolling(d,p[0,:,0])


class Calibration(unittest.TestCase):
    def setUp(self):
        self.f = example()

    def test_invalid(self):
        f = self.f
        for bad in (f.iloc[1:], pd.concat([f,f.iloc[:1]]), f.assign(probability=np.inf),
                    f.assign(cutoff_day=f.day+pd.Timedelta(days=1)),
                    f.assign(result=f.result.mask(f.index==0,0)),
                    f.assign(year=2023), f.assign(stream=0), f.assign(model="other")):
            with self.assertRaises(ValueError):
                hc.analyze(bad, repeats=2)

    def test_cutoff(self):
        f = self.f
        p,b,_,_,n = rolling(f)
        np.testing.assert_array_equal(n, [0,1,2,2,2,5])
        altered = f.copy()
        changed = f.game_id.ge(2)
        altered.loc[changed,"result"] = 1-f.result[changed]
        pp,bb,*_ = rolling(altered)
        np.testing.assert_array_equal(p[:5],pp[:5])
        np.testing.assert_array_equal(b[:5],bb[:5])
        changed_p = f.assign(probability=f.probability.mask(f.game_id.ge(3),.01))
        np.testing.assert_array_equal(b[:5], rolling(changed_p)[1][:5])

    def test_cold_and_extremes(self):
        p,b,ess,failed,n = rolling(self.f)
        self.assertTrue(np.isfinite(p).all())
        self.assertFalse(failed.any())
        self.assertTrue((p[0]==0).all())
        self.assertEqual(p[1,0],1.)
        self.assertTrue((p[1,1:] < 1).all())
        self.assertTrue((b[0]==0).all())
        np.testing.assert_allclose(ess[:,1],n)

    def test_recency_and_shrinkage(self):
        b,_ = hc._fit(np.zeros(2),np.array([1.,0.]),np.array([.5,1.]),.2)
        self.assertLess(b,0)
        self.assertAlmostEqual(.5-1.5*hc._expit(b)-b/.04,0)
        _,beta,ess,*_ = rolling(self.f)
        self.assertLess(ess[2,4],ess[2,1])
        self.assertLess(beta[2,4],beta[2,1])
        self.assertLess(beta[1,2],beta[1,1])
        self.assertLess(beta[1,1],beta[1,3])

    def test_streams_and_pairing(self):
        s = hc.analyze(self.f,repeats=40)
        r = hc.analyze(self.f.sample(frac=1, random_state=4),repeats=40)
        pd.testing.assert_frame_equal(s,r)
        self.assertFalse({"game_id","day","cutoff_day","result"} & set(s))
        self.assertTrue(s.groupby(["stream","model","year","subset","band"]).n.nunique().eq(1).all())
        a = s.query("stream == 'pooled' and model == 'CleanClock' and year == 'all'")
        self.assertTrue(a.query("subset == 'strict'").n.eq(1).all())
        self.assertTrue(a.query("subset == 'all' and band == 'middle'").n.eq(4).all())
        z = a.query("subset == 'all' and band == 'all'")
        self.assertAlmostEqual(z.iloc[0].expected,2.9)
        for m in ["logloss","brier"]:
            np.testing.assert_allclose(z[m]-z.iloc[0][m],z[m+"_delta"],atol=1e-14)
            self.assertTrue(np.isfinite(z[m]).all())

    def test_day_cluster(self):
        d,_ = hc._panel(self.f)
        lo,hi = hc._intervals(d.iloc[:4],np.array([[1.],[2.],[3.],[4.]]),100,1)
        self.assertAlmostEqual(lo[0],5/3)
        self.assertAlmostEqual(hi[0],3.)
        lo,hi = hc._intervals(d.iloc[2:4],np.array([[1.],[3.]]),100,1)
        np.testing.assert_array_equal(lo,hi)
        self.assertEqual(lo[0],2)

    def test_full_contract(self):
        f = self.f
        extra = f[f.model.ne("TrackRun2")].copy()
        extra.model += "47"
        d,p = hc._panel(pd.concat([f,extra]))
        np.testing.assert_array_equal(p,hc._panel(f)[1])
        self.assertAlmostEqual(p[0,4,0],.4)
