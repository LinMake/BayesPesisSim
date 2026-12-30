import unittest

import pandas as pd

from pesisresearch.reply_structure import audit, prepare
from test_rotation_exposure import half


def reply():
    d = half([1, 2, 3, 4, 10, 5], made=[0, 0, 0, 1, 1, 0],
             runs=[0]*5 + [3], mask=[0, 1, 3, 7, 7, 7],
             inning=3, turn=1, end="winning_turn")
    d["margin"] = -2
    d.loc[5, "same_third"] = 0
    d.loc[5, "third_scored"] = 0
    return d


def panel():
    d = reply()
    sim = d.drop(columns=["same_third", "third_scored"]).assign(source="model", draw=1)
    return pd.concat([sim, d], ignore_index=True)


class Structure(unittest.TestCase):
    def test_routes(self):
        tables = audit(panel().sample(frac=1, random_state=2))
        self.assertFalse(tables["loaded"].missing.any())
        a = tables["continuity"]
        self.assertTrue(a.priority.all())
        self.assertEqual(a.missing.sum(), 2)
        obs = a[(~a.missing) & (a.source == "observed")].iloc[0]
        self.assertEqual((obs.previous_role, obs.role, obs.continuity), (4, 2, 0))
        self.assertEqual((obs.other_runs, obs.winning_runs, obs.third_scores), (3, 3, 0))
        self.assertTrue(pd.isna(obs.success_rate))
        self.assertEqual(a.unattributed_runs.sum(), 3)
        self.assertAlmostEqual(tables["depths"].residual.abs().sum(), 0)

    def test_confirmed(self):
        d = reply()
        d.loc[5, ["attempt", "success", "third_scored"]] = 1
        x = prepare(d).iloc[-1]
        self.assertEqual((x.attempts, x.successes, x.other_runs), (1, 1, 2))
        d.loc[5, "success"] = 0
        with self.assertRaises(ValueError):
            prepare(d)

    def test_quarantine(self):
        d = reply()
        d.loc[5, "slot"] = 10
        x = prepare(d).iloc[-1]
        self.assertEqual((x.quarantine, x.raw_winning_runs, x.runs_clean), (1, 3, 0))

    def test_missing_half_and_no_routes(self):
        a = half([1, 2, 3], made=[1, 1, 1]).assign(margin=0)
        x = audit(pd.concat([a, a.assign(source="sim"), a.assign(inning=3, turn=1)]))
        self.assertTrue(x["loaded"].empty)
        self.assertEqual(x["omissions"].iloc[0].status, "missing")
        self.assertEqual(x["states"].missing.sum(), 3)

    def test_reject_mismatch(self):
        d = panel()
        d.loc[0, "margin"] = 0
        with self.assertRaises(ValueError):
            audit(d)
        with self.assertRaises(ValueError):
            audit(pd.concat([panel(), reply().assign(game_id=2)]))

    def test_multiple_draws(self):
        x = panel()
        d = audit(pd.concat([x, x[x.source == "model"].assign(draw=2)]))["states"]
        self.assertEqual(d[d.source == "model"].chances_per_100.sum(), 300)
        self.assertEqual(d[d.source == "observed"].chances_per_100.sum(), 300)

    def test_shared_states_only(self):
        d = panel()
        d.loc[5, "runs"] = 0
        d.loc[5, "end"] = ""
        states = audit(d)["states"]
        cell = states[(states.source == "model") & (states.outs == 2)].iloc[0]
        self.assertEqual(cell.delta_any_run_rate, -1.)
        self.assertTrue(pd.isna(cell.delta_success_rate))

    def test_cross_half_reset(self):
        d = reply()
        d.loc[0, "same_third"] = 1
        with self.assertRaises(ValueError):
            prepare(d)

    def test_conservation(self):
        d = prepare(panel())
        self.assertTrue((d.third_scores.astype(int) + d.other_runs +
                         d.unattributed_runs).eq(d.runs_clean).all())
        self.assertTrue((d.quarantine.astype(int) + d.clean).eq(d.appearances).all())

    def test_unknown_attempt_outcome(self):
        d = panel()
        d.loc[5, "attempt"] = 1
        table = audit(d)["loaded"]
        cell = table[table.source.eq("model")].iloc[0]
        self.assertEqual((cell.attempts, cell.known_outcomes), (1, 0))
        self.assertTrue(pd.isna(cell.success_rate))
