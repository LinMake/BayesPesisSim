import unittest

import numpy as np
import pandas as pd

from pesisresearch.first_holds import classify, joint, PICKOFF
from pesisresearch.conditional import partition_draw, record_first


class TestFirstHolds(unittest.TestCase):
    def test_only_direct_pickoffs_and_live_stays(self):
        a = pd.DataFrame(dict(game_id=range(9), period=0, inning=1, turn=0, appearance=0,
                              batter=8, runner=7, slot=2, outs=0, label=[2]*6+[1, 2, 2],
                              runs=0, t=9))
        r = a[joint.KEYS].assign(origin=1, runner=7, isolated=True, quarantined=False,
                                 linked=True, unaligned=False, state_batter=8, batters=1,
                                 third_out=False, resolution="hold", labels=";final=1")
        r.loc[2, "third_out"] = True
        r.loc[3:6, "resolution"] = "out"
        for i, suffix in enumerate(["", " lukkarin toimesta", " ulkopelaajan toimesta"], 3):
            r.loc[i, "labels"] = PICKOFF + suffix + ";final=0"
        r.loc[6, "labels"] = "eteni|" + PICKOFF + ";final=0"
        r.loc[7, "runner"] = 99
        p = a[joint.KEYS].assign(actions="paloi", actors="8")
        p.loc[1, "actions"] = "laiton|paloi"
        p.loc[8, "actions"] = ""
        self.assertEqual(classify(a, r, p).category.tolist(), [2, 4, 4, 3, 3, 3, 1, 5, 5])

    def test_reweight_and_audit_shared_destination(self):
        # Failure and pickoff both produce item 9. The accepted item alone
        # cannot identify their separate contributions.
        cdf = np.zeros((1, 1, 15, 125))
        slope = np.zeros((1, 1, 24, 125))
        c = np.full((1, 1, 3), 0.6)
        cdf[0, 0, 0, 9:] = 1
        slope[0, 0, 0, 2:9] = 0.6
        cdf[0, 0, 12, 9:] = 0.4
        slope[0, 0, 6, 9] = slope[0, 0, 7, 2] = 0.6
        slope[0, 0, 9, 9] = 0.4
        extra = (cdf, slope, c, c)
        row = np.zeros(163)
        for u in (np.arange(140) + 0.5) / 140:
            item = partition_draw(extra, 0, 0, 0, 0.5, u, 0, 1)
            record_first(row, extra, 0, 0, 0, item, 0.5, 0, 1)
        np.testing.assert_allclose(row[133:143], [30, 30, 0, 80, 0, 0, 140, 30, 60, 30])
