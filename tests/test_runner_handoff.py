"""Standalone contract checks for the runner handoff. No sibling branch is needed."""
import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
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
    "movement_rows", "batter_conflicts", "movement_checks", "movement_model", "movement_chains",
    "runner_tracking", "runner_outcomes", "joint_advance", "runner_memory", "simulation_precision",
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


def consistent(case, states, plays):
    """States agree with the first and last play of each appearance; halves are complete."""
    p = plays.sort_values("sequence")
    first = p.drop_duplicates(ri.KEYS).set_index(ri.KEYS)
    last = p.drop_duplicates(ri.KEYS, keep="last").set_index(ri.KEYS)
    s = states.set_index(ri.KEYS)
    first, last = first.reindex(s.index), last.reindex(s.index)
    bits = list(enumerate(ri.BASES))
    mask = sum(first[f"{b}_before"].notna().astype(int) * (1 << i) for i, b in bits)
    case.assertTrue((s.s == 8 * first.outs_before + mask).all())
    dest = sum(last[f"{b}_after"].notna().astype(int) * (1 << i) for i, b in bits)
    t = np.where(last.outs_after >= 3, 24, 8 * last.outs_after + dest)
    case.assertTrue((s.t == t).all())
    case.assertTrue((s.runs == p.groupby(ri.KEYS).runs_added.sum().reindex(s.index)).all())
    case.assertFalse(p.duplicated(["game_id", "sequence"]).any())
    # Halves start empty and appearances are consecutive from 1.
    for _, g in states.groupby(ri.HALF):
        case.assertEqual(g.appearance.tolist(), list(range(1, len(g) + 1)))
        case.assertEqual(g.s.iloc[0], 0)
        case.assertEqual(g.t.iloc[-1], 24)
        case.assertTrue((g.s.iloc[1:].to_numpy() == g.t.iloc[:-1].to_numpy()).all())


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
        invalid = labels[~labels.valid].groupby("reason").size().to_dict()
        self.assertEqual(invalid, {
            "missing_actors": 2, "unknown_runner": 2, "kunnari_unverified": 3,
            "runs_exceed_departures": 3, "kunnari_contradicted": 3, "outs_exceed_departures": 3,
            "technical_out": 3, "batter_conflict": 3,
        })
        self.assertTrue(labels.reason[labels.valid].eq("ok").all())
        for key in [(0, 1), (1, 10), (10, 20), (20, 24), (4, 26), (3, 13)]:
            n = ((labels.s == key[0]) & (labels["item"] == key[1]) & labels.valid
                 & (labels.year < ri.EVAL)).sum()
            self.assertGreaterEqual(n, 5, key)
        sparse = (labels.s == 0) & (labels["item"] == 2) & (labels.year < ri.EVAL)
        self.assertEqual(sparse.sum(), 2)
        ambiguous = labels[(labels.s == 3) & (labels["item"] == 13) & (labels.year < ri.EVAL)]
        self.assertEqual(ambiguous.src3.value_counts().to_dict(), {2: 12, 1: 6})

    def test_states_match_plays(self):
        consistent(self, self.states, self.plays)

    def test_actors_are_participants(self):
        unaligned = 0
        for row in self.plays.itertuples(index=False):
            names = [int(x) for x in row.actors.split(",") if x]
            before = {getattr(row, f"{b}_before") for b in ri.BASES}
            self.assertTrue(set(names) <= before | {row.batter})
            actions = [a for a in row.actions.split("|") if a not in ("technical", "")]
            if row.actions and len(actions) != len(names):
                unaligned += 1
                self.assertEqual(actions[0], ri.KUNNARI)
        self.assertEqual(unaligned, 3)

    def test_kunnari_markers(self):
        # Every marker is a named action; verified ones are aligned to the play's batter.
        p = self.plays.merge(self.labels[ri.KEYS + ["evidence", "script"]], on=ri.KEYS)
        marked = p[p.actions.str.contains(ri.KUNNARI, regex=False)]
        self.assertEqual(marked.evidence.value_counts().to_dict(),
                         {"kunnari": 54, "unaligned": 3, "contradicted": 3})
        for row in marked.itertuples(index=False):
            pairs = dict(zip(row.actions.split("|"), row.actors.split(",")))
            if row.evidence == "kunnari":
                self.assertEqual(int(pairs[ri.KUNNARI]), row.batter)
                self.assertEqual(row.third_after, row.batter)
            if row.evidence == "contradicted":
                self.assertNotEqual(int(pairs[ri.KUNNARI]), row.batter)
        k = self.labels[self.labels.kunnari.eq(1)]
        self.assertEqual(sorted(set(zip(k.s, k["item"]))), [(0, 29), (1, 54), (3, 62)])
        self.assertTrue((k[ri.SOURCES].to_numpy() == [0, 0, 4]).all())
        self.assertTrue(k.valid.all())
        # Enough earlier-season support for min_support 5 at every key of the engine halves.
        past = self.labels[self.labels.valid & (self.labels.year < ri.EVAL)]
        n = past.groupby(["s", "item"]).size()
        for moves, split, *_ in ri.KCASES:
            keys = list(moves.items()) + [(s, i) for s, f in split.items() for i in f]
            for key in keys:
                self.assertGreaterEqual(n.get(key, 0), 5, key)

    def test_disputed_rows_keep_raw_sources(self):
        labels = self.labels
        bad = labels[labels.reason.isin(ri.COUNTED)]
        self.assertTrue((bad[ri.SOURCES] == -1).all(axis=None))
        raw = set(zip(bad.reason, bad.s, bad["item"], map(tuple, bad[ri.RAW].to_numpy())))
        self.assertEqual(raw, {
            ("kunnari_unverified", 0, 29, (0, 0, 4)),
            ("runs_exceed_departures", 0, 29, (0, 0, 4)),
            ("kunnari_contradicted", 3, 62, (0, 0, 4)),
            ("outs_exceed_departures", 0, 9, (4, 0, 0)),
            ("technical_out", 0, 9, (4, 0, 0)),
        })
        self.assertTrue(labels.technical[labels.reason.eq("technical_out")].all())
        tech = labels[labels.script.eq("HT") & labels.technical]
        self.assertEqual(set(zip(tech.s, tech["item"], tech.valid)), {(1, 9, True)})

    def test_shuffle_changes_one_season_labels_only(self):
        states, plays, labels = ri.replay(shuffle=ri.EVAL)
        pd.testing.assert_frame_equal(states, self.states)
        late = labels.year == ri.EVAL
        pd.testing.assert_frame_equal(labels[~late], self.labels[~late])
        self.assertFalse(labels[late].equals(self.labels[late]))
        again = ri.replay()
        pd.testing.assert_frame_equal(again[1], self.plays)

    def test_extra_half(self):
        _, _, labels = ri.replay(years=(2022,), games=1, extra=[ri.HC])
        row = labels[(labels.s == 0) & (labels["item"] == 9) & labels.script.eq("")]
        self.assertEqual(row[ri.RAW].values.tolist(), [[4, 0, 0]])
        self.assertEqual(row.reason.tolist(), ["outs_exceed_departures"])

    def test_engine_cases_follow_replay(self):
        # The deterministic engine halves visit legal labelled transitions only.
        keys = set(zip(self.labels.s, self.labels["item"]))
        for moves, split, hitter, nxt, runs in ri.KCASES:
            base = ri.deterministic(moves, split)
            self.assertEqual(base.shape, (4, 261, 24, 125))
            for s, item in moves.items():
                self.assertIn((s, item), keys)
                self.assertEqual(int(np.searchsorted(base[0, 0, s], 0.3, side="right")), item)
            (s, (fail, success)), = split.items()
            self.assertEqual(int(np.searchsorted(base[0, 0, s], 0.7, side="right")), success)
            self.assertEqual(fail // 25, 0)
            self.assertEqual(success // 25, 1)
            self.assertEqual(nxt, hitter + 1)
            self.assertIn(runs, (1, 2))


class SkipReplayTests(unittest.TestCase):
    """The trailing-skip fixture and the plain reading of the shared rule."""

    @classmethod
    def setUpClass(cls):
        cls.states, cls.plays, cls.labels, cls.twin = ri.skipped({})
        cls.expect = ri.scripted(cls.plays, cls.twin)

    def test_default_replay_unchanged(self):
        _, plays, labels = ri.replay()
        self.assertFalse(labels.trimmed.any())
        self.assertTrue(labels.raw_reason.eq(labels.reason).all())
        self.assertFalse(plays.actions.str.split("|").map(lambda x: "skip" in x).any())

    def test_twin_drops_only_scripted_skips(self):
        states, twin, labels = ri.replay(extra=ri.TRIMMED + ri.GENUINE, drop=True)
        pd.testing.assert_frame_equal(states, self.states)
        pd.testing.assert_frame_equal(labels, self.labels)
        pd.testing.assert_frame_equal(twin, self.twin)
        consistent(self, self.states, self.plays)
        consistent(self, self.states, self.twin)
        dropped = self.plays[self.expect]
        self.assertEqual(len(dropped), len(self.plays) - len(self.twin))
        self.assertEqual(len(dropped), 13 * 3)
        self.assertTrue(dropped.actions.eq("skip").all())
        self.assertTrue(dropped.actors.eq(dropped.batter.astype(str)).all())
        self.assertTrue(dropped.runs_added.eq(0).all() and dropped.outs_added.eq(0).all())
        self.assertTrue(dropped.outs_after.eq(dropped.outs_before).all())
        for b in ri.BASES:
            x, y = dropped[f"{b}_before"], dropped[f"{b}_after"]
            self.assertTrue(((x == y) | (x.isna() & y.isna())).fillna(False).all())

    def test_labels(self):
        labels = self.labels
        self.assertEqual(ri.check_rows(labels), [])
        trimmed = labels[labels.trimmed.gt(0)]
        self.assertEqual(trimmed.groupby("script").trimmed.sum().to_dict(),
                         dict(SK1=6, SK2=15, SK3=9, SK4=6, SKI=3))
        self.assertTrue(trimmed.raw_reason.eq(ri.CONFLICT).all())
        self.assertEqual(trimmed.reason.value_counts().to_dict(),
                         {"ok": 24, "outs_exceed_departures": 3})
        conflict = labels[labels.reason.eq(ri.CONFLICT)]
        self.assertEqual(sorted(set(conflict.script)), sorted(ri.GENUINE + ["HB"]))
        self.assertEqual(conflict.script.value_counts().unique().tolist(), [3])
        k = trimmed[trimmed.kunnari.eq(1)]
        self.assertEqual(set(zip(k.script, k.s, k["item"], k.src3)), {("SK3", 0, 29, 4)})
        wound = self.plays[self.plays.actions.str.contains("haavoittui")]
        self.assertEqual(len(wound), 3)

    def test_reference_marks_the_scripted_plays(self):
        self.assertTrue(ri.reference_skips(self.plays).eq(self.expect).all())
        order = np.random.default_rng(1).permutation(len(self.plays))
        shuffled = self.plays.iloc[order].set_axis(pd.Index(order * 5 + 2))
        got = ri.reference_skips(shuffled)
        self.assertTrue(got.index.equals(shuffled.index))
        self.assertTrue(np.array_equal(got.to_numpy(), self.expect.to_numpy()[order]))
        self.assertFalse(ri.reference_skips(self.twin).any())

    def test_reference_rejects_each_break(self):
        p = self.plays
        group = p[self.expect].drop_duplicates(ri.KEYS)[ri.KEYS].iloc[[0]]
        rows = p.reset_index().merge(group, on=ri.KEYS).set_index("index").index
        last = rows[-1]
        breaks = {
            "actor": ("actors", "1"),
            "action": ("actions", "skip|eteni"),
            "run": ("runs_added", 1),
            "out": ("outs_added", 1),
            "outs after": ("outs_after", 3),
            "snapshot": ("first_after", ri.SUB),
            "return": ("batter", p.batter[rows[0]]),
        }
        for name, (col, value) in breaks.items():
            bad = p.copy()
            bad.loc[last, col] = value
            got = ri.reference_skips(bad)
            self.assertFalse(got[rows].any(), name)
            self.assertTrue(got.drop(rows).eq(self.expect.drop(rows)).all(), name)
        # A pure skip of the original batter leaves no active play: nothing is marked.
        bad = p.copy()
        bad.loc[rows[0], ["actions", "actors"]] = ["skip", str(p.batter[rows[0]])]
        self.assertFalse(ri.reference_skips(bad)[rows].any())

    def test_perturb(self):
        p, edits = ri.perturb(self.plays, np.random.default_rng(0))
        self.assertGreater(edits, 0)
        self.assertTrue(p.index.is_unique)
        self.assertFalse(p.index.equals(self.plays.index))
        self.assertEqual(sorted(zip(p.game_id, p.sequence)),
                         sorted(zip(self.plays.game_id, self.plays.sequence)))
        same, edits = ri.perturb(self.plays, np.random.default_rng(0), share=0)
        self.assertEqual(edits, 0)
        self.assertTrue(ri.reference_skips(same).eq(ri.scripted(same, self.twin)).all())
        self.assertEqual(int(ri.reference_skips(same).sum()), int(self.expect.sum()))


class RoundTripTests(unittest.TestCase):
    """Integer width differs by platform; everything else must survive exactly."""

    def setUp(self):
        frame = pd.DataFrame(FIXTURE).assign(kunnari=0, evidence="none", reason="ok")
        self.rows = frame.astype({c: np.int32 for c in ["year", "game_id", "item"]})
        self.rows["kunnari"] = self.rows.kunnari.astype(np.int8)

    def test_int32_written_int64_read(self):
        self.assertEqual(self.rows["item"].dtype, np.int32)
        wide = self.rows.astype({c: np.int64 for c in ["year", "game_id", "item", "kunnari"]})
        self.assertFalse(wide.equals(self.rows))  # the strict comparison that failed
        self.assertEqual(ri.same_rows(self.rows, wide), [])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            self.rows.to_csv(path, index=False)
            back = pd.read_csv(path)
        self.assertEqual(back["item"].dtype, np.int64)
        self.assertEqual(ri.same_rows(self.rows, back), [])
        self.assertEqual(ri.same_rows(back, self.rows), [])

    def test_negative_controls(self):
        wide = self.rows.astype({"item": np.int64})
        changed = wide.copy()
        changed.loc[2, "item"] = 14
        self.assertIn("item: values differ in 1 rows", ri.same_rows(self.rows, changed))
        big = wide.assign(game_id=wide.game_id.astype(np.int64) + 2**40)
        lossy = big.astype({"game_id": np.int32})  # wraps silently
        self.assertTrue(ri.same_rows(big, lossy))
        self.assertEqual(ri.same_rows(big, big.astype({"game_id": "Int64"})), [])
        cases = {
            "float": wide.astype({"item": float}),
            "non-integer": wide.assign(item=wide["item"] + 0.5),
            "nan": wide.assign(item=wide["item"].where(wide.index != 1)),
            "nullable missing": wide.astype({"item": "Int64"}).assign(
                item=lambda x: x["item"].where(x.index != 1)),
            "out of range": wide.assign(item=wide["item"] + 125),
            "negative source": wide.assign(src2=wide.src2 - 2),
            "bool as int": wide.assign(valid=wide.valid.astype(int)),
            "flipped flag": wide.assign(valid=~wide.valid),
            "row order": wide.iloc[::-1],
            "fewer rows": wide.iloc[1:],
            "missing column": wide.drop(columns="src3"),
            "source label": wide.assign(evidence="kunnari"),
            "reason": wide.assign(reason=["ok"] * 5 + ["passing"]),
            "uint64 overflow": wide.assign(game_id=np.full(6, 2**63, np.uint64)),
        }
        for name, other in cases.items():
            self.assertTrue(ri.same_rows(self.rows, other), name)
        self.assertTrue(ri.same_rows(self.rows.astype({"s": float}), wide))
        # Integral floats are rejected too: the type check comes before any cast.
        self.assertTrue(ri.same_rows(wide.astype({"year": float}), wide))
        self.assertIn("valid: dtypes", ri.same_rows(self.rows, cases["bool as int"])[0])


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

    def test_event_stages_only_with_events(self):
        seen = []

        def stage(name):
            return lambda ctx, out: (seen.append(name), out.add(name, True))

        with mock.patch.object(ri, "STAGES", [("core", stage("core"))]), \
                mock.patch.object(ri, "EVENT_STAGES", [("events", stage("events"))]):
            code, text = run([], required={})
            self.assertEqual((code, seen), (0, ["core"]))
            code, text = run(["--events"], required={})
            self.assertEqual((code, seen), (0, ["core", "core", "events"]))
        self.assertIn("stages run 2/2", text)

    def test_skip_stages_registered(self):
        self.assertIn(("skips #1->#2", ri.stage_skips), ri.STAGES)
        self.assertIn(("skips #6->#7", ri.stage_skip_events), ri.EVENT_STAGES)
        self.assertIn("trailing_skips", ri.REQUIRED["pesisresearch.movement_rows"])
        self.assertIn("trailing_skips", ri.EVENTS["pesisresearch.runner_outcomes"])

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
