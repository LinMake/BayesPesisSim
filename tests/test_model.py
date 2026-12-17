"""Small deterministic tests require no proprietary archive."""
import unittest
import pandas as pd
import numpy as np
from bayespesissim.betting.bankroll import kelly, settle
from bayespesissim.simulation.markov import compare, halfdist
from bayespesissim.simulation.transitions import expectancy
from bayespesissim.betting.market import pool


class ModelTests(unittest.TestCase):
    def test_absorption(self):
        transitions = np.zeros((24, 5, 25))
        transitions[:, 0, 24] = 0.75
        transitions[:, 1, 24] = 0.25
        expected, variance = expectancy(transitions)
        np.testing.assert_allclose(expected[:-1], 0.25)
        distribution = halfdist(transitions, np.array([0.0]))
        np.testing.assert_allclose(distribution.sum(), 1)
        win, tie = compare(distribution, distribution)
        np.testing.assert_allclose(2 * win + tie, 1)

    def test_kelly_cap_and_edge(self):
        np.testing.assert_allclose(
            kelly(np.array([2.0, 2.0, 2.0]), np.array([0.45, 0.53, 0.8]), 0.25, 0.05, 0.1),
            [0, 0, 0.05],
        )

    def test_simultaneous_stakes(self):
        frame = pd.DataFrame(
            dict(day=[1, 1], result=[1, 0], odds_home=[2.0, 2.0], odds_away=[2.0, 2.0])
        )
        bets, wealth = settle(frame, frame.odds_home * 0.45, frame.odds_away * 0.05, 0, 1, 1, 1000)
        np.testing.assert_allclose(bets.stake, [500, 500])
        self.assertAlmostEqual(wealth.iloc[-1], 1000)

    def test_market_uses_only_completed_dates(self):
        frame = pd.DataFrame(
            dict(day=[1, 1, 2], market=[0.5] * 3, selected=[0.75] * 3, result=[0, 0, 1])
        )
        old = pool(frame)
        frame.loc[0, "result"] = 1
        new = pool(frame)
        np.testing.assert_allclose(old.pooled[:2], new.pooled[:2])
        self.assertNotEqual(old.pooled.iloc[-1], new.pooled.iloc[-1])
