import unittest

import numpy as np
import pandas as pd
from numba import njit, _helperlib

from pesisresearch import conditional as engine
from pesisresearch import role_context_capture as capture
from test_role_kernel_trace import training


@njit
def next_random():
    return np.random.random(16)


def fixture(name):
    base = np.ones((4, 261, 24, 125))
    for state, item in [(0, 17), (17, 23), (23, 41), (16, 24)]:
        base[:, :, state, :item] = 0
    intercept = np.ones((4, 261, 6, 125))
    intercept[:, :, 2, :23] = 0
    rate = np.full((4, 261, 6), .6)
    policy = (np.ones((5, 4, 24, 2)), np.ones((4, 3, 9, 9)),
              np.ones((150, 8, 1)), np.ones((150, 8, 1, 3)))
    tracking = (np.zeros((24, 125, 2), dtype=np.int64),
                np.zeros((1, 3), dtype=np.int64), np.ones(1))
    return dict(trials=2, seed=201, base=base, joker=np.zeros((24, 9, 3)),
                skip=np.ones((3, 9, 9)), theta=np.full((1, 2, 12), .05),
                effects=np.zeros((1, 2, 2)), mode=np.ones(1, dtype=int), shoot=np.ones(1),
                extra=(intercept, np.zeros_like(intercept), rate, rate),
                probs=np.full((1, 2, 12, 6), .75), paired=True, target=4,
                choices=np.zeros((1, 2, 192, 9, 3)), audit=2, rule=capture.roles.RULE[name],
                playoffs=np.zeros(1, dtype=bool), skills=np.full((1, 2, 12, 24, 125), .35),
                matchups=np.full((1, 2, 3, 12, 40), .1), tracking=tracking,
                inning_policy=policy if name == "CleanClock" else None)


class TestCapture(unittest.TestCase):
    def paired(self, name, args):
        baseline = engine.games(**args)
        state = _helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())
        expected = next_random()
        result, rows = capture.capture(name, 2023, [42], 100, **args)
        self.assertEqual(state, _helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr()))
        np.testing.assert_array_equal(expected, next_random())
        for control, recorded in zip(baseline, result):
            np.testing.assert_array_equal(control, recorded)
        return rows

    def test_paired(self):
        for name in capture.roles.RULE:
            rows = self.paired(name, fixture(name))
            self.assertEqual(rows["item"].tolist(), [17, 23, 41, 24]*4)
            self.assertEqual(rows.stop.sum(), 4)
            self.assertTrue(rows[rows.s.eq(17)].q.eq(.75).all())
            self.assertTrue(rows[rows.s.eq(17)].delta.eq(.1).all())
            self.assertTrue(rows.j.eq(140).all())
            self.assertEqual(set(rows.draw), {100, 101})
            self.assertTrue(rows[rows["item"].eq(41)].terminal.eq(False).all())
            np.testing.assert_array_equal(rows.skill.iloc[1], np.full(125, .35))

    def test_target(self):
        args = fixture("FourthOpen")
        # Four batters through the first three innings. Only home scores in inning four.
        args["base"][:, :, 0, 8:] = 1.
        args["base"][:, :, 8, :17] = 0.
        args["extra"][0][:, :, 2, 16:] = 1.
        args["extra"][1][:, :, 2, 16:23] = -1.
        args["probs"][:] = 0.
        args["probs"][:, 0, 5, 2] = 1.
        rows = self.paired("FourthOpen", args)
        hits = rows[rows.target_hit.eq(1)]
        self.assertEqual(len(hits), 2)
        self.assertTrue(hits["item"].eq(41).all())
        self.assertTrue(hits.stop.all() and not hits.terminal.any())

    def test_exhaustion_and_unknown(self):
        args = fixture("CleanClock")
        args["base"][:, :, 0, :19] = 0.
        args["base"][:, :, 19, :17] = 0.
        args["base"][:, :, 17, 17:] = 1.
        args["probs"][:] = -1.
        args["matchups"][:, :, 0, :, 12] = -.36
        rows = self.paired("CleanClock", args)
        self.assertEqual(rows.exhausted.sum(), 4)
        self.assertTrue(rows[rows.stop].appearance.eq(12).all())
        self.assertTrue(rows[rows.s.eq(17)].fallback.all())
        self.assertTrue(rows.unknown_owner.any())
        self.assertTrue(rows[rows.unknown_owner].delta.eq(-.36).all())

    def test_join_and_report(self):
        name = "CleanClock"
        rows = capture.capture(name, 2023, [42], 100, **fixture(name))[1]
        archive = rows[capture.KEY + ["s", "slot", "item", "stop"]].copy()
        archive["runs"] = archive["item"] // 25
        anchors = capture.reconcile(archive.sample(frac=1), rows)
        self.assertEqual(len(anchors), 8)
        self.assertTrue(anchors.skill_available.all())
        fit = capture.roles.fit(training(), 2023, name)
        report = capture.diagnostics(fit, anchors)
        self.assertFalse({"game_id", "draw", "owner", "q", "skill"} & set(report))
        self.assertEqual(report[report.stage.eq("accepted_law")].contexts.sum(), 8)
        missing = capture.reconcile(archive.drop(columns="item"))
        self.assertFalse(missing.j_available.any() or missing.item_available.any())
        self.assertTrue(capture.diagnostics(fit, missing).status.eq("missing_ability").any())
        for bad in [archive.iloc[:-1], pd.concat([archive, archive.iloc[:1]]),
                    archive.assign(item=0), archive.assign(slot=4), archive.assign(runs=5)]:
            with self.assertRaises(ValueError):
                capture.reconcile(bad, rows)

    def test_wrong_path(self):
        with self.assertRaises(ValueError):
            capture.capture("CleanClock", 2023, [1], 0, **fixture("FourthOpen"))

    def test_no_item_comparison(self):
        name = "FourthOpen"
        args = fixture(name)
        rows = capture.capture(name, 2023, [42], 100, **args)[1]
        a = capture.reconcile(rows[capture.KEY + ["s", "slot"]], rows)
        self.assertFalse(a.item_checked.any())
        self.assertTrue(a.item_available.all())
        args["matchups"] = None
        with self.assertRaises(ValueError):
            capture.capture(name, 2023, [42], 100, **args)

    def test_empty_continuation(self):
        args = fixture("FourthOpen")
        args["extra"][0][:, :, 2, 16:] = 1.
        rows = self.paired("FourthOpen", args)
        self.assertEqual(rows["item"].tolist(), [17, 16, 24]*4)
        self.assertFalse(rows[rows["item"].eq(16)].stop.any())
        self.assertTrue(rows[rows["item"].eq(24)].stop.all())
