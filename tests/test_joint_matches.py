import unittest

import numpy as np
import pandas as pd
from scipy.special import expit
from pesisresearch.conditional import proposal_rate
from pesisresearch.joint_matches import MODELS, table


class JointMatchTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(24).reshape(1, 2, 12)
        self.arms = np.array([[30, 31]])
        self.opp = np.array([[40, 41]])
        self.base = np.zeros((1, 2, 3, 12, 13))
        self.base[:, :, :2, :, :12] = -0.12
        self.models = {}
        for origin in range(3):
            for defense in [False, True]:
                coef = dict(
                    ctx=pd.Series(np.arange(36) / 100),
                    batter=pd.Series({0: 0.12}),
                    runner=pd.Series({2: 0.3}),
                    pitcher=pd.Series({30: -0.1}),
                )
                if defense:
                    coef["opp"] = pd.Series({40: -0.4})
                self.models[origin, defense] = dict(intercept=0.1, fields=list(coef), coef=coef)

    def build(self, name):
        return table(name, self.base, self.models, self.ids, self.arms, self.opp)

    def test_isolated_changes(self):
        # Compare only the active columns when the direct proposal first appears.
        before = self.build(MODELS[0])
        for name, origin in zip(MODELS[1:], [0, 1, 0, 1, 1, 2, 2, 2, 0, 1, 2]):
            after = self.build(name)
            width = before.shape[-1]
            changed = np.any(before != after[..., :width], axis=(0, 1, 3, 4))
            self.assertEqual(list(np.flatnonzero(changed)), [origin], name)
            before = after

    def test_first_replaces_old_rate_and_removes_runner_tilt(self):
        q = np.full((12, 6), 0.61)
        m = self.build("Defense1")[0, 0]
        self.assertTrue((m[0, :, :13] == 0).all())
        for outs in range(3):
            logit = 0.1 + 0.12 + 0.12 * outs - 0.1 - 0.4
            self.assertAlmostEqual(proposal_rate(q, m, 0, outs, 2), expit(logit + 0.3))
            self.assertAlmostEqual(proposal_rate(q, m, 0, outs, 12), expit(logit))
        self.assertEqual(proposal_rate(q, m, 0, 4, 2), 0.61)
        self.assertEqual(proposal_rate(q, None, 0, 1, 2), 0.61)
        self.assertEqual(proposal_rate(q, self.base[0, 0], 0, 1, 2), 0.61)

    def test_neutral_unseen_team_and_players(self):
        m = self.build("Defense123")
        np.testing.assert_array_equal(m[0, 1, 1:, :, :13], 0)
        self.assertAlmostEqual(m[0, 0, 1, 0, 2], 0.3 + 0.12 - 0.1 - 0.4)
        self.assertAlmostEqual(m[0, 0, 2, 0, 12], 0.12 - 0.1 - 0.4)
