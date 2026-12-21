"""Standalone contract checks for the runner handoff. No sibling branch is needed."""
import contextlib
import importlib.util
import io
import subprocess
import sys
import unittest
from unittest import mock
import numpy as np
import pandas as pd
from pesisresearch import runner_integration as ri

# The synthetic fixture bundled with #1-#5 (docs/tasks/runner-*.json), copied verbatim.
FIXTURE = [
    dict(year=2021, game_id=1, s=0, item=1, src1=4, src2=0, src3=0, valid=True),
    dict(year=2021, game_id=2, s=1, item=3, src1=4, src2=1, src3=0, valid=True),
    dict(year=2022, game_id=3, s=3, item=13, src1=4, src2=0, src3=2, valid=True),
    dict(year=2022, game_id=4, s=3, item=13, src1=4, src2=0, src3=1, valid=True),
    dict(year=2023, game_id=5, s=4, item=26, src1=4, src2=0, src3=0, valid=True),
    dict(year=2023, game_id=6, s=17, item=24, src1=0, src2=0, src3=0, valid=True),
]
SIBLINGS = [
    "movement_rows", "movement_checks", "movement_model", "movement_chains", "runner_tracking",
    "runner_outcomes", "joint_advance", "runner_memory", "simulation_precision",
]


def empirical(rows, year):
    """Hand-built lookup from complete valid rows before year, as the contract describes."""
    past = rows[(rows.year < year) & rows.valid]
    out = {}
    for (s, item), g in past.groupby(["s", "item"]):
        src, n = np.unique(g[ri.SOURCES].to_numpy(np.int8), axis=0, return_counts=True)
        order = np.argsort(-n, kind="stable")
        cdf = np.cumsum(n[order]) / n.sum()
        cdf[-1] = 1.0
        out[(int(s), int(item))] = (src[order], cdf)
    return out


def run(argv, **kw):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = ri.main(argv, **kw)
    return code, buffer.getvalue()


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(FIXTURE)

    def test_fixture_rows(self):
        self.assertEqual(ri.check_rows(self.rows), [])

    def test_bad_rows(self):
        cases = [
            ("src2", 3, 1),  # duplicate source
            ("src1", 0, 0),  # occupied destination without a source
            ("src2", 2, 4),  # source from an empty base (s=4 has only third)
            ("src1", 4, 5),  # terminal row not cleared
            ("src1", 7, 0),  # out of range
        ]
        for col, value, i in cases:
            bad = self.rows.copy()
            bad.loc[i, col] = value
            self.assertTrue(ri.check_rows(bad), (col, value, i))
        self.assertTrue(ri.check_rows(self.rows.drop(columns="valid")))
        self.assertTrue(ri.check_rows(self.rows.astype({"valid": int})))
        self.assertTrue(ri.check_rows(self.rows.astype({"src1": float})))
        # Invalid rows carry no label and are not checked for legality.
        invalid = self.rows.assign(src1=-1, src2=-1, src3=-1, valid=False)
        self.assertEqual(ri.check_rows(invalid), [])

    def test_lookup(self):
        lookup = empirical(self.rows, 2023)
        self.assertEqual(ri.check_lookup(lookup), [])
        self.assertEqual(sorted(lookup), [(0, 1), (1, 3), (3, 13)])
        src, cdf = lookup[(3, 13)]
        self.assertEqual((src.shape, cdf.tolist()), ((2, 3), [0.5, 1.0]))
        self.assertEqual(sorted(empirical(self.rows, 2024)), [(0, 1), (1, 3), (3, 13), (4, 26),
                                                              (17, 24)])

    def test_bad_lookup(self):
        src = np.array([[4, 0, 2], [4, 0, 1]], np.int8)
        bad = [
            {(3, 13): (src, np.array([0.5, 0.9]))},
            {(3, 13): (src.astype(np.int64), np.array([0.5, 1.0]))},
            {(3, 13): (src, np.array([0.5, 1.0], np.float32))},
            {(3, 13): (src[[0, 0]], np.array([0.5, 1.0]))},
            {(3, 13): (src, np.array([1.0, 1.0]))},
            {(3, 13): (np.array([[4, 0, -1]], np.int8), np.array([1.0]))},
            {(17, 24): (np.array([[4, 0, 0]], np.int8), np.array([1.0]))},
            {(1, 13): (src[:1], np.array([1.0]))},
            {(24, 0): (np.zeros((1, 3), np.int8), np.array([1.0]))},
            {(3, 13): (src[:0], np.zeros(0))},
        ]
        for lookup in bad:
            self.assertTrue(ri.check_lookup(lookup), lookup)

    def test_compiled(self):
        lookup = empirical(self.rows, 2024)
        index = np.zeros((24, 125, 2), np.int64)
        src, cdf, offset = [], [], 0
        for (s, item), (a, c) in sorted(lookup.items()):
            index[s, item] = offset, len(a)
            src.append(a)
            cdf.append(c)
            offset += len(a)
        compiled = (index, np.concatenate(src), np.concatenate(cdf))
        self.assertEqual(ri.check_compiled(compiled, lookup), [])
        index[0, 1, 1] = 0
        self.assertTrue(ri.check_compiled(compiled, lookup))


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, cls.plays, cls.labels = ri.replay()

    def test_seasons(self):
        years = sorted(self.labels.year.unique())
        self.assertEqual(years, [2021, 2022, 2023])
        self.assertGreaterEqual(sum(y < ri.EVAL for y in years), 2)
        unseen = self.labels[(self.labels.s == 1) & (self.labels["item"] == 6)]
        self.assertEqual(unseen.year.tolist(), [ri.EVAL])

    def test_labels_follow_contract(self):
        labels = self.labels
        self.assertEqual(ri.check_rows(labels), [])
        self.assertFalse(labels.duplicated(ri.KEYS).any())
        self.assertEqual(int((~labels.valid).sum()), 4)
        for key in [(0, 1), (1, 10), (10, 20), (20, 24), (4, 26), (3, 13)]:
            n = ((labels.s == key[0]) & (labels["item"] == key[1]) & labels.valid
                 & (labels.year < ri.EVAL)).sum()
            self.assertGreaterEqual(n, 5, key)
        sparse = (labels.s == 0) & (labels["item"] == 2) & (labels.year < ri.EVAL)
        self.assertEqual(sparse.sum(), 2)
        ambiguous = labels[(labels.s == 3) & (labels["item"] == 13) & (labels.year < ri.EVAL)]
        self.assertEqual(ambiguous.src3.value_counts().to_dict(), {2: 12, 1: 6})

    def test_states_match_plays(self):
        p = self.plays.sort_values("sequence")
        first = p.drop_duplicates(ri.KEYS).set_index(ri.KEYS)
        last = p.drop_duplicates(ri.KEYS, keep="last").set_index(ri.KEYS)
        s = self.states.set_index(ri.KEYS)
        first, last = first.reindex(s.index), last.reindex(s.index)
        bits = list(enumerate(ri.BASES))
        mask = sum(first[f"{b}_before"].notna().astype(int) * (1 << i) for i, b in bits)
        self.assertTrue((s.s == 8 * first.outs_before + mask).all())
        dest = sum(last[f"{b}_after"].notna().astype(int) * (1 << i) for i, b in bits)
        t = np.where(last.outs_after >= 3, 24, 8 * last.outs_after + dest)
        self.assertTrue((s.t == t).all())
        self.assertTrue((s.runs == p.groupby(ri.KEYS).runs_added.sum().reindex(s.index)).all())
        self.assertFalse(p.duplicated(["game_id", "sequence"]).any())
        # Halves start empty and appearances are consecutive from 1.
        for _, g in self.states.groupby(ri.HALF):
            self.assertEqual(g.appearance.tolist(), list(range(1, len(g) + 1)))
            self.assertEqual(g.s.iloc[0], 0)
            self.assertEqual(g.t.iloc[-1], 24)
            self.assertTrue((g.s.iloc[1:].to_numpy() == g.t.iloc[:-1].to_numpy()).all())

    def test_actors_are_participants(self):
        for row in self.plays.itertuples(index=False):
            names = [int(x) for x in row.actors.split(",") if x]
            before = {getattr(row, f"{b}_before") for b in ri.BASES}
            self.assertTrue(set(names) <= before | {row.batter})
            if row.actions:
                self.assertEqual(len(row.actions.split("|")), len(names))

    def test_shuffle_changes_one_season_labels_only(self):
        states, plays, labels = ri.replay(shuffle=ri.EVAL)
        pd.testing.assert_frame_equal(states, self.states)
        late = labels.year == ri.EVAL
        pd.testing.assert_frame_equal(labels[~late], self.labels[~late])
        self.assertFalse(labels[late].equals(self.labels[late]))
        again = ri.replay()
        pd.testing.assert_frame_equal(again[1], self.plays)

    def test_probe_half(self):
        _, _, labels = ri.replay(years=(2022,), games=1, extra=[ri.HC])
        row = labels[(labels.s == 0) & (labels["item"] == 9)]
        self.assertEqual(row[ri.SOURCES].values.tolist(), [[4, 0, 0]])


class CommandTests(unittest.TestCase):
    def test_reports_missing(self):
        fake = {
            "pesisresearch.no_such_runner_module": ["x"],
            "pesisresearch.turns": ["HALF", "no_such_attribute"],
            "pesisresearch.conditional": ["next_owners:no_such_parameter"],
        }
        gone = ri.missing(fake)
        self.assertEqual(len(gone), 3)
        self.assertIn("no_such_runner_module", gone[0])
        self.assertIn("turns.no_such_attribute", gone[1])
        self.assertIn("next_owners(..., no_such_parameter=)", gone[2])
        code, text = run([], required=fake)
        self.assertEqual(code, 2)
        self.assertIn("INTEGRATION FAILED", text)
        self.assertNotIn("PASS", text)

    def test_real_requirements_named(self):
        gone = " ".join(ri.missing({**ri.REQUIRED, **ri.EVENTS}))
        for name in {**ri.REQUIRED, **ri.EVENTS}:
            if importlib.util.find_spec(name) is None:
                self.assertIn(f"module {name} ", gone)
                self.assertIn(ri.OWNERS[name.rsplit(".", 1)[-1]], gone)

    def test_failed_stage_is_not_success(self):
        def broken(ctx, out):
            out.add("fine", True)
            raise RuntimeError("sibling exploded")

        def never(ctx, out):
            raise AssertionError("must not run after a failure")

        with mock.patch.object(ri, "STAGES", [("broken", broken), ("later", never)]):
            code, text = run([], required={})
        self.assertEqual(code, 1)
        self.assertIn("FAIL broken: stage raised", text)
        self.assertIn("stages run 1/2", text)
        self.assertIn("INTEGRATION FAILED", text)

    def test_empty_stage_list_cannot_pass_with_failures(self):
        def failing(ctx, out):
            out.add("check", False, "detail")

        with mock.patch.object(ri, "STAGES", [("one", failing)]):
            code, text = run([], required={})
        self.assertEqual(code, 1)
        self.assertIn("FAIL one: check | detail", text)

    def test_no_sibling_import(self):
        code = (
            "import sys, pesisresearch.runner_integration as r; "
            f"print([m for m in {SIBLINGS!r} if 'pesisresearch.' + m in sys.modules])"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True)
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
