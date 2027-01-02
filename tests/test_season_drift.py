import unittest

import numpy as np
import pandas as pd

from pesisresearch import season_drift as sd


def example():
    forecasts, prices = [], []
    for year in (2023,2024,2025,2026):
        for i in range(6):
            key = year*10+i
            day = pd.Timestamp(year,6,1+i//2)
            for stream in range(4):
                for j,model in enumerate(sd.MODELS):
                    p = [.5,.55,.7,.62,.65][j] + .02*stream
                    forecasts.append(dict(game_id=key, year=year, day=day,
                                          cutoff_day=day-pd.Timedelta(days=int(i>0)),
                                          stream=stream, model=model, result=i%2, probability=p))
            if year >= 2025 and i < 5:
                price = ([4,2,2,2,1.3] if year == 2025 else [2,2,2,1.3,1.3])[i]
                prices.append(dict(game_id=key, odds_home=price, odds_away=2))
    return pd.DataFrame(forecasts), pd.DataFrame(prices)


class Drift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f, cls.o = example()
        cls.s, cls.mix, cls.b = sd.analyze(cls.f, cls.o, repeats=40)

    def test_bad_panels(self):
        f,o = self.f,self.o
        for bad in (f.iloc[1:], pd.concat([f,f.iloc[:1]]), f.assign(probability=np.inf),
                    f.assign(cutoff_day=f.day+pd.Timedelta(days=1)),
                    f.assign(result=f.result.mask(f.index==0,1)), f.assign(stream=0)):
            with self.assertRaises(ValueError):
                sd.analyze(bad,o)
        for bad in (pd.concat([o,o]), o.assign(game_id=o.game_id+100),
                    o.assign(odds_home=1), o.assign(odds_away=np.nan)):
            with self.assertRaises(ValueError):
                sd.analyze(f,bad)

    def test_pool_and_market(self):
        d,p = sd._panel(self.f,self.o)
        self.assertAlmostEqual(d.loc[20250,"market"], 1/3)
        self.assertAlmostEqual(p[0,0,0], .53)
        g = self.s.query("stream == 'pooled' and year == 2025 and band == 'all' and series == 'TrackRun2'")
        self.assertEqual(g.set_index("subset").n.to_dict(),
                         dict(all=6,strict=5,priced=5,priced_strict=4,unpriced=1))
        self.assertAlmostEqual(g[g.subset.eq("all")].brier.iloc[0], (.53**2+.47**2)/2)
        for report in (self.s,self.mix,self.b):
            self.assertFalse({"game_id","day","cutoff_day"} & set(report))

    def test_contrasts(self):
        g = self.s.query("stream == 'pooled' and subset == 'priced' and band == 'all'")
        for metric in ("logloss","brier"):
            v = g.pivot(index="year",columns="series",values=metric)
            for name in sd.MODELS:
                self.assertAlmostEqual(v.loc["change",name],v.loc[2026,name]-v.loc[2025,name])
                self.assertAlmostEqual(v.loc["change",name],
                                       v.loc["change","market"]+v.loc["change",name+"-market"])
            self.assertAlmostEqual(v.loc["change","CleanClock47-CleanClock"],
                                   v.loc["change","CleanClock47"]-v.loc["change","CleanClock"])
            np.testing.assert_allclose(self.mix[metric+"_change"],
                                       self.mix[metric+"_mix"]+self.mix[metric+"_within"],atol=1e-12)
        row = self.mix.query("subset == 'priced'").iloc[0]
        self.assertAlmostEqual(row.excluded_2025,.2)
        self.assertTrue(row["sparse"])

    def test_no_shared_bands(self):
        s = self.s.query("band == 'low' or (band == 'middle' and year == 2026)")
        m = pd.DataFrame(sd._mix(s))
        self.assertTrue(m.shared.eq(0).all() and m.brier_change.isna().all())

    def test_paired_days(self):
        d,p = sd._panel(self.f,self.o)
        g = d[d.year.eq(2025)].iloc[:2]
        names,v = sd._values(g,p[0,12:14])
        draws = sd._sample(g,v,20,np.random.default_rng(42))
        np.testing.assert_allclose(draws,np.broadcast_to(v.mean(0),draws.shape))
        np.testing.assert_allclose(draws[:,names.index("CleanClock47-CleanClock")],
                                   draws[:,2]-draws[:,1],atol=1e-12)

    def test_policy(self):
        d,p = sd._panel(self.f,self.o)
        x = self.b.query("stream == 'pooled' and subset == 'priced'")
        for year in (2025,2026,"continuous"):
            mask = d.market.notna()
            if year != "continuous":
                mask &= d.year.eq(year)
            home = pd.Series(p[0,:,2],index=d.index)[mask]
            bets,path = sd.settle(d[mask],home,1-home,.10,.05,.25,1000)
            r = x[x.year.eq(year)].set_index("model").loc["CleanClock47"]
            for key,val in sd.describe(bets,path,1000).items():
                np.testing.assert_allclose(r[key],val)
            self.assertAlmostEqual(r.selection+r.stake_effect,r.profit_delta)

    def test_combined(self):
        g = self.s.query("stream == 'pooled' and subset == 'priced' and band == 'middle' and series == 'TrackRun2'")
        annual = g[g.year.isin([2025,2026])]
        combined = g[g.year.eq("combined")].iloc[0]
        self.assertEqual(combined.n,annual.n.sum())
        self.assertAlmostEqual(combined.brier,np.average(annual.brier,weights=annual.n))
