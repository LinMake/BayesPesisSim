import unittest

import numpy as np
import pandas as pd

from pesisresearch.late_order import verified_gaps, returns, skips, pressure
from pesisresearch.conditional import late_weight


class LateTests(unittest.TestCase):
    def test_exact_gap_across_joker(self):
        d = pd.DataFrame(dict(game_id=1,period=0,inning=0,turn=0,
                              slot=[8,10,2,4],appearance=[1,2,3,4],
                              cursor=[0,8,8,2],gap=[0,0,2,1]))
        markers = {(1,0,0,0,1):[9],(1,0,0,0,2):[1],(1,0,0,0,3):[4]}
        np.testing.assert_array_equal(verified_gaps(d,markers), [False,False,True,False])
        d.loc[2:,"inning"] = 1
        self.assertFalse(verified_gaps(d,markers).any())

    def test_reweight_same_slot_only(self):
        base = np.tile(np.arange(1,10)/9,(9,1))
        d = pd.DataFrame(dict(links=[True]*10,s=9,cursor_next=2,returns=True))
        cdf = returns(d,base)
        np.testing.assert_allclose(cdf[8],base)
        np.testing.assert_allclose(cdf[:,:,8],1)
        p = np.diff(cdf[9,2],prepend=0)
        np.testing.assert_allclose(p[:-1],p[0])
        self.assertGreater(p[-1],1/9)

    def test_unverified_gap_excluded(self):
        base = np.ones((3,9,9))
        d = pd.DataFrame(dict(gap=[2,2],eligible_gap=True,clean=True,
                              marked=[True,False],cursor=1,outs=2))
        cdf = skips(d,base)
        self.assertAlmostEqual(cdf[2,1,1],30/31)
        self.assertEqual(cdf[2,1,2],1)

    def test_pressure_limited_to_late_turns(self):
        d = pd.DataFrame(dict(left=[1,4,5,6], clean=True,usable=True,s=16,
                              end="three_outs",t=[24,16,16,24],
                              out=[True,False,False,True],third=[True,False,False,True],
                              score=[False,False,False,False]))
        weights, scoring = pressure(d)
        for w in (weights,scoring):
            self.assertTrue(np.all((w>0)&(w<=1)))
            self.assertEqual(late_weight((w,w),4,16,16),1)
            self.assertLess(late_weight((w,w),1,16,16),late_weight((w,w),1,16,24))
            np.testing.assert_equal(w[1:],1)
