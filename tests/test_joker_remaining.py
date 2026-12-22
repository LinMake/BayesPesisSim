import unittest

import numpy as np
import pandas as pd

from pesisresearch.conditional import inning_choice
from pesisresearch.joker_remaining import adjust, exposure, fit
from pesisresearch.joker_remaining_report import counts, rates


class TestRemaining(unittest.TestCase):
    def test_mask_is_measured_before_choice(self):
        cells = np.zeros((4, 150, 8, 4))
        cells[0, 0, 0, 1] = 2
        cells[0, 1, 1, 3] = 2
        cells[0, 2, 5, 0] = 2
        cells[0, 3, 7, 0] = 1
        a = counts(exposure(cells, 2023, "test"))
        z = rates(a, ["appearance"])
        np.testing.assert_array_equal(z.mean_left, [3, 2, 1, 0])
        np.testing.assert_array_equal(z.free11, [2, 2, 2, 0])
        self.assertTrue(np.isnan(z.if_available.iloc[-1]))
        cells[0, 1, 1, 1] = 1
        with self.assertRaises(ValueError):
            counts(exposure(cells, 2023, "test"))

    def test_count_pool_then_split(self):
        d = pd.DataFrame(dict(appearance=[3]*40, used=[1]*20+[2]*20,
                              choice=[2]*20+[0]*20))
        joint = np.array([[0, .1, .1]]*20 + [[.1, 0, .1]]*20)
        count, exact, share = fit(d, joint)
        self.assertGreater(count[2,1], 1)
        self.assertEqual(count[2,1], count[2,2])
        self.assertGreater(exact[2,1], exact[2,2])
        self.assertGreater(share[2,1,1], share[2,1,2])
        np.testing.assert_equal(exact[3:], 1)
        np.testing.assert_equal(share[:,7], 1)

    def test_direct_and_simulated_probabilities_agree(self):
        joint = np.array([[.15, 0, .25]])
        mix = np.array([[2., 4., .75]])
        adjusted = adjust(joint, np.array([[1.5]]), mix)
        draws = [inning_choice(joint[0].cumsum(), 1.5, mix[0], (i+.5)/10000)
                 for i in range(10000)]
        np.testing.assert_allclose(np.bincount(draws)[:3]/10000, adjusted[0], atol=.0001)
        self.assertEqual(adjusted[0,1], 0)
        np.testing.assert_allclose(adjusted.sum(), .5)
