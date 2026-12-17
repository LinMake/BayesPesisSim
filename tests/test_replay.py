import unittest
from bayespesissim.rules.periods import capacity, direct, decision
from bayespesissim.reconstruction.replay import play, replay, FIELDS


def event(
    kind="o",
    batter=11,
    snap=(11, None, None, None),
    stats=None,
    names=(),
    words=(),
    start=False,
    inning=0,
    hit=None,
    pair=None,
):
    item = (snap, stats or {}, names, (batter,), words, None, start)
    return (kind, 3 if kind == "osc" else 0, inning, 0, 1, batter, hit, pair, 1, None, None, [item])


def simulate(*events):
    squads = [({1: 11, 2: 12, 3: 13, 10: 20}, [11]), ({1: 21}, [21])]
    return replay((99, 1, 2, squads, events), 2026, 1)


class TestReplay(unittest.TestCase):
    def test_periods_outweigh_runs(self):
        self.assertEqual(decision([11, 0, 0, 1, 0, 1, 0, 0], {0, 1, 2}, False, False), 0)
        self.assertEqual(decision([1, 1, 1, 0, 0, 0, 0, 0], {0, 1}, False, False), 1)

    def test_tied_periods(self):
        scores = [2, 2, 1, 1, 0, 0, 2, 3]
        self.assertIsNone(decision(scores, {0, 1, 3}, False, False))
        self.assertEqual(decision(scores, {0, 1, 3}, False, True), 0)
        self.assertIsNone(decision(scores, {0, 1, 2}, False, False))

    def test_continuation(self):
        self.assertEqual(decision([2, 0] + [0] * 6, {0}, True, False), 1)
        self.assertIsNone(decision([2, 0] + [0] * 6, {0}, False, False))

    def test_formats(self):
        self.assertFalse(direct(2023, 1))
        self.assertTrue(direct(2024, 1))
        self.assertFalse(direct(2024, 2))
        self.assertEqual([capacity(y, i) for y in (2025, 2026) for i in (0, 1)], [5, 3, 5, 5])

    def test_homer_then_run(self):
        bases = [None] * 3
        self.assertIsNone(play(bases, 11, 11, (), (), {"homerun": 1}))
        self.assertEqual(bases, [None, None, 11])
        self.assertIsNone(play(bases, 11, 12, ("kotipesään",), (), {"score": 1}))
        self.assertEqual(bases, [None] * 3)

    def test_joker_and_skip(self):
        r = simulate(
            event(start=True),
            event(batter=20, start=True),
            event(batter=12, words=("jätettiin välistä",)),
            event(batter=13, start=True),
        )
        self.assertEqual(r[6]["order"], 0)
        self.assertEqual((r[3][0]["jokers"], r[3][0]["skips"], r[3][0]["pa"]), (1, 1, 3))

    def test_technical(self):
        r = simulate(event("x", stats={"out": 1}, words=("Tekninen palo",)))
        self.assertEqual(r[3][0]["outs"], 1)
        self.assertEqual(r[6]["technical"], 1)

    def test_interruption(self):
        for hit, next_batter in [(2, 11), (3, 12)]:
            r = simulate(
                event(start=True), event(hit=hit), event(inning=1, batter=next_batter, start=True)
            )
            self.assertEqual(r[6]["carry"], 0)

    def test_pairs_independent(self):
        r = simulate(
            event("osc", pair=0, snap=(11, None, None, 12), names=("palo",)),
            event(
                "osc",
                pair=1,
                snap=(11, None, None, 13),
                names=("kunnari ja juoksu",),
                stats={"oscscore": 2},
            ),
        )
        rows = [dict(zip(FIELDS, e)) for e in r[4]]
        self.assertEqual([x["third_before"] for x in rows], [12, 13])
        self.assertIsNone(rows[0]["third_after"])
        self.assertEqual(r[0][6], 2)

    def test_snapshot_warning(self):
        r = simulate(event(start=True, snap=(11, None, None, 12)))
        self.assertEqual(r[6]["snapshot"], 1)
        self.assertIsNone(r[1])
        self.assertEqual(sum(r[0]), 0)
