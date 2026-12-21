import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from pesisresearch.movement_model import (
    audit,
    conservative,
    diagnostics,
    evaluate,
    fit_lookup,
    main,
    reason,
    score,
)

FIXTURE = Path(__file__).resolve().parents[1] / "docs" / "tasks" / "runner-estimate.json"


def fixture(repeat=1):
    frame = pd.read_json(FIXTURE)
    frames = [frame.assign(game_id=frame.game_id + 100 * i) for i in range(repeat)]
    return pd.concat(frames, ignore_index=True)


def rows(spec, year=2022, valid=True):
    """spec: list of (s, item, sources, count)."""
    out = []
    for s, item, src, n in spec:
        for _ in range(n):
            out.append(dict(year=year, game_id=len(out), s=s, item=item, valid=valid))
            out[-1].update(src1=src[0], src2=src[1], src3=src[2])
    return pd.DataFrame(out)


def same(a, b):
    return a.keys() == b.keys() and all(
        np.array_equal(a[k][0], b[k][0]) and np.array_equal(a[k][1], b[k][1]) for k in a
    )


class LookupTests(unittest.TestCase):
    def test_fixture_alternatives(self):
        lookup = fit_lookup(fixture(3), 2023, min_support=3)
        sources, cdf = lookup[(3, 13)]
        self.assertEqual(sources.dtype, np.int8)
        self.assertEqual(cdf.dtype, np.float64)
        self.assertEqual(sources.tolist(), [[4, 0, 1], [4, 0, 2]])
        self.assertEqual(cdf.tolist(), [0.5, 1.0])
        self.assertEqual(lookup[(0, 1)][0].tolist(), [[4, 0, 0]])
        self.assertEqual(lookup[(1, 3)][0].tolist(), [[4, 1, 0]])
        # 2023 rows are held out of the 2023 forecast.
        self.assertEqual(set(lookup), {(0, 1), (1, 3), (3, 13)})
        self.assertEqual(set(fit_lookup(fixture(3), 2024, 3)), set(lookup) | {(4, 26), (17, 24)})

    def test_unequal_counts(self):
        frame = pd.concat(
            [fixture(), rows([(3, 13, (4, 0, 2), 3), (3, 13, (4, 0, 1), 1)])], ignore_index=True
        )
        sources, cdf = fit_lookup(frame, 2023, 1)[(3, 13)]
        self.assertEqual(sources.tolist(), [[4, 0, 2], [4, 0, 1]])
        np.testing.assert_allclose(np.diff(cdf, prepend=0), [4 / 6, 2 / 6])

    def test_normalization(self):
        spec = [(3, 13, (4, 0, 2), 3), (3, 13, (4, 0, 1), 7), (3, 13, (1, 0, 2), 1)]
        lookup = fit_lookup(rows(spec), 2023, 1)
        for sources, cdf in lookup.values():
            self.assertEqual(cdf[-1], 1.0)
            self.assertTrue((np.diff(cdf) >= 0).all())
            self.assertEqual(len(sources), len(cdf))
        self.assertEqual(lookup[(3, 13)][0].tolist(), [[4, 0, 1], [4, 0, 2], [1, 0, 2]])

    def test_support_threshold(self):
        frame = fixture(4)
        self.assertIn((3, 13), fit_lookup(frame, 2023, 8))
        self.assertNotIn((0, 1), fit_lookup(frame, 2023, 5))
        self.assertIn((0, 1), fit_lookup(frame, 2023, 4))
        with self.assertRaises(ValueError):
            fit_lookup(frame, 2023, 0)
        table = diagnostics(frame, 2023, 5).set_index(["s", "item"])
        self.assertEqual(table.loc[(3, 13), "status"], "supported")
        self.assertEqual(table.loc[(0, 1), "status"], "sparse")
        self.assertEqual(table.loc[(4, 26), "status"], "unseen")
        self.assertEqual(table.loc[(4, 26), "test"], 4)
        self.assertEqual(table.loc[(3, 13), "assignments"], 2)

    def test_terminal(self):
        lookup = fit_lookup(fixture(), 2024, 1)
        self.assertEqual(lookup[(17, 24)][0].tolist(), [[0, 0, 0]])
        self.assertEqual(reason(17, 24, (1, 0, 0)), "terminal")
        with self.assertRaises(ValueError):
            fit_lookup(rows([(17, 24, (4, 0, 0), 1)]), 2023)

    def test_malformed(self):
        cases = {
            (3, 13, (4, 0, 0)): "occupancy",
            (3, 6, (0, 2, 1)): "passing",
            (4, 2, (0, 3, 0)): "backwards",
            (1, 3, (4, 4, 0)): "duplicate",
            (1, 6, (0, 4, 2)): "empty source",
            (0, 26, (4, 0, 0)): "conservation",
            (9, 1, (4, 0, 0)): "outs",
            (0, 1, (5, 0, 0)): "code",
            (24, 1, (4, 0, 0)): "state",
        }
        for (s, item, src), why in cases.items():
            self.assertEqual(reason(s, item, src), why)
            with self.assertRaises(ValueError):
                fit_lookup(rows([(s, item, src, 1)]), 2023)
        for s, item, src in [(3, 13, (1, 0, 2)), (4, 26, (4, 0, 0)), (3, 6, (0, 4, 1))]:
            self.assertEqual(reason(s, item, src), "")

    def test_unresolved_and_invalid_excluded(self):
        frame = pd.concat(
            [
                rows([(3, 13, (4, 0, 2), 2)]),
                rows([(3, 13, (4, 0, -1), 5)]),
                rows([(3, 13, (9, 9, 9), 5)], valid=False),
            ],
            ignore_index=True,
        )
        self.assertEqual(fit_lookup(frame, 2023, 1)[(3, 13)][0].tolist(), [[4, 0, 2]])
        self.assertEqual(
            audit(frame).value_counts().to_dict(), dict(complete=2, unresolved=5, invalid=5)
        )
        table = diagnostics(frame, 2023, 1)
        self.assertEqual(table[["train", "train_unresolved", "train_invalid"]].values.tolist(),
                         [[2, 5, 5]])

    def test_future_labels_ignored(self):
        frame = fixture(5)
        lookup = fit_lookup(frame, 2023, 1)
        changed = frame.copy()
        future = changed.year >= 2023
        changed.loc[future, ["src1", "src2", "src3"]] = 9
        changed.loc[future, "s"] = 99
        changed.loc[future, "valid"] = ~changed.loc[future, "valid"]
        self.assertTrue(same(lookup, fit_lookup(changed, 2023, 1)))
        self.assertTrue(same(lookup, fit_lookup(frame[~future], 2023, 1)))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.train = rows(
            [
                (3, 13, (4, 0, 2), 3),
                (3, 13, (4, 0, 1), 1),
                (0, 1, (4, 0, 0), 5),
                (1, 3, (4, 1, 0), 2),
            ]
        )
        test = rows(
            [
                (3, 13, (4, 0, 1), 1),
                (0, 1, (4, 0, 0), 1),
                (1, 3, (4, 1, 0), 1),
                (17, 24, (0, 0, 0), 1),
                (4, 26, (4, 0, 0), 1),
                (1, 3, (4, -1, 0), 1),
            ],
            year=2023,
        )
        excluded = rows([(1, 3, (4, 1, 0), 1)], year=2023, valid=False)
        self.frame = pd.concat([self.train, test, excluded], ignore_index=True)

    def test_known_brier(self):
        lookup = fit_lookup(self.train, 2023, 4)
        frame = rows([(3, 13, (4, 0, 1), 1), (3, 13, (4, 0, 2), 1), (1, 3, (4, 1, 0), 1)])
        result = score(lookup, frame)
        self.assertEqual(result.covered.tolist(), [True, True, False])
        np.testing.assert_allclose(result.brier_joint[:2], [1.125, 0.125])
        np.testing.assert_allclose(result.p_joint[:2], [0.25, 0.75])
        np.testing.assert_allclose(result.brier3[:2], [1.125, 0.125])
        np.testing.assert_allclose(result.brier1[:2], [0, 0])
        self.assertEqual(result.pred3.tolist(), [2, 2, -1])
        self.assertTrue(np.isnan(result.brier_joint[2]))

    def test_unsupported_outcome(self):
        lookup = fit_lookup(rows([(3, 13, (4, 0, 2), 5)]), 2023)
        result = score(lookup, rows([(3, 13, (4, 0, 1), 1)])).iloc[0]
        self.assertFalse(result.supported)
        self.assertEqual(result.p_joint, 0)
        self.assertEqual(result.brier_joint, 2.0)
        self.assertEqual(result.brier3, 2.0)

    def test_conservative_translation(self):
        frame = rows(
            [
                (0, 1, (4, 0, 0), 1),
                (1, 6, (0, 4, 1), 1),
                (2, 5, (4, 0, 2), 1),
                (1, 1, (4, 0, 0), 1),
                (1, 27, (0, 4, 0), 1),
                (4, 24, (0, 0, 0), 1),
            ]
        )
        self.assertEqual(
            conservative(frame).values.tolist(),
            [[4, 0, 0], [0, 4, 1], [4, 0, 2], [-1, 0, 0], [0, -1, 0], [0, 0, 0]],
        )

    def test_fallback_and_denominators(self):
        table = evaluate(self.frame, 2023, 4).set_index(["method", "base"])
        self.assertTrue((table.transitions == 5).all())
        self.assertTrue((table.excluded == 2).all())
        self.assertTrue((table["keys"] == 2).all())
        cols = ["eligible", "identified", "abstained", "correct", "wrong", "brier_n"]
        expected = {
            ("next_owners", "1"): [4, 2, 2, 2, 0, 2],
            ("next_owners", "2"): [1, 1, 0, 1, 0, 1],
            ("next_owners", "3"): [1, 0, 1, 0, 0, 0],
            ("next_owners", "joint"): [4, 2, 2, 2, 0, 2],
            ("lookup", "1"): [4, 2, 2, 2, 0, 2],
            ("lookup", "2"): [1, 0, 1, 0, 0, 0],
            ("lookup", "3"): [1, 1, 0, 0, 1, 1],
            ("lookup", "joint"): [4, 2, 2, 1, 1, 2],
            ("lookup+fallback", "1"): [4, 3, 1, 3, 0, 3],
            ("lookup+fallback", "2"): [1, 1, 0, 1, 0, 1],
            ("lookup+fallback", "3"): [1, 1, 0, 0, 1, 1],
            ("lookup+fallback", "joint"): [4, 3, 1, 2, 1, 3],
        }
        for key, values in expected.items():
            self.assertEqual(table.loc[key, cols].tolist(), values, key)
        self.assertEqual(table.loc[("next_owners", "joint"), "brier"], 0)
        self.assertEqual(table.loc[("lookup", "joint"), "brier"], 1.125 / 2)
        self.assertEqual(table.loc[("lookup", "3"), "brier"], 1.125)
        self.assertEqual(table.loc[("lookup+fallback", "joint"), "brier"], 1.125 / 3)
        self.assertEqual(table.loc[("lookup", "1"), "coverage"], 0.5)
        self.assertEqual(table.loc[("lookup+fallback", "joint"), "accuracy"], 2 / 3)
        self.assertEqual(table.loc[("lookup+fallback", "joint"), "correct_rate"], 0.5)

    def test_cli(self):
        frame = pd.concat([fixture(5).assign(year=lambda f: f.year + 2), self.frame])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.csv"
            frame.to_csv(path, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(path), "--out", folder, "--min-support", "3"])
            folds = pd.read_csv(Path(folder) / "folds.csv")
            self.assertEqual(sorted(folds.year.unique()), [2023, 2024, 2025, 2026])
            self.assertEqual(len(folds), 4 * 3 * 4)
            self.assertTrue(folds.evaluation.str.contains("not whole-half").all())
            support = pd.read_csv(Path(folder) / "transitions.csv")
            self.assertTrue(support.status.isin(["supported", "sparse", "unseen"]).all())
            self.assertTrue((Path(folder) / "audit.csv").exists())
            again = Path(folder) / "again"
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(path), "--out", str(again), "--min-support", "3"])
            self.assertEqual(
                (Path(folder) / "folds.csv").read_text(), (again / "folds.csv").read_text()
            )


if __name__ == "__main__":
    unittest.main()
