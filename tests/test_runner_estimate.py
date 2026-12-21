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


def rows(spec, year=2022, valid=True, **extra):
    """spec: list of (s, item, sources, count). extra: constant evidence columns."""
    out = []
    for s, item, src, n in spec:
        for _ in range(n):
            out.append(dict(year=year, game_id=len(out), s=s, item=item, valid=valid))
            out[-1].update(src1=src[0], src2=src[1], src3=src[2], **extra)
    return pd.DataFrame(out)


def verified(spec, year=2022):
    return rows(spec, year, kunnari=1, marker=True, technical=False, evidence="kunnari")


def plain(spec, year=2022, valid=True, evidence="none", technical=False):
    marker = evidence != "none"
    return rows(spec, year, valid, kunnari=0, marker=marker, technical=technical,
                evidence=evidence)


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


class KunnariTests(unittest.TestCase):
    """Shared evidence contract: a verified kunnari batter scores and stays on third."""

    def test_reason(self):
        legal = [(0, 29, (0, 0, 4)), (3, 62, (0, 0, 4)), (1, 54, (0, 0, 4))]
        for s, item, src in legal:
            self.assertEqual(reason(s, item, src, 1), "")
            self.assertEqual(reason(s, item, src, 0), "unverified kunnari")
            self.assertEqual(reason(s, item, src), "unverified kunnari")
        # Runs exceed departures even allowing the kunnari.
        self.assertEqual(reason(0, 54, (0, 0, 4), 1), "conservation")
        self.assertEqual(reason(1, 79, (0, 0, 4), 1), "conservation")
        # Kunnari evidence needs the batter on third, a run and a live play.
        for s, item, src in [(0, 9, (4, 0, 0)), (0, 4, (0, 0, 4)), (0, 49, (0, 0, 0)),
                             (0, 29, (0, 0, -1))]:
            self.assertEqual(reason(s, item, src, 1), "kunnari")
        for value in (2, -1, 0.5):
            self.assertEqual(reason(0, 29, (0, 0, 4), value), "kunnari")
        # Technical or multi-out anomaly: batter to first with an out and nobody departing.
        self.assertEqual(reason(0, 9, (4, 0, 0)), "conservation")
        self.assertEqual(reason(0, 17, (4, 0, 0)), "conservation")
        # A departing runner makes the same technical out ordinary.
        self.assertEqual(reason(1, 9, (4, 0, 0)), "")
        # Ordinary checks are not waived by evidence.
        self.assertEqual(reason(3, 62, (0, 0, 4), 1), "")
        self.assertEqual(reason(5, 54, (0, 0, 4), 1), "")
        self.assertEqual(reason(4, 29, (0, 0, 4), 0), "")
        self.assertEqual(reason(4, 79, (0, 0, 4), 1), "conservation")
        self.assertEqual(reason(0, 29, (0, 0, 4), 1), reason(0, 29, (0, 0, 4), True))

    def test_same_tuple_different_evidence(self):
        supported = verified([(0, 29, (0, 0, 4), 5)])
        unsupported = plain([(0, 29, (0, 0, 4), 1)], evidence="unaligned")
        frame = pd.concat([supported, unsupported], ignore_index=True)
        status = audit(frame)
        self.assertEqual(status.tolist(), ["complete"] * 5 + ["malformed:unverified kunnari"])
        with self.assertRaises(ValueError):
            fit_lookup(frame, 2023)
        # The same disputed copy marked invalid by the export is excluded, not fatal.
        frame.loc[5, "valid"] = False
        self.assertEqual(audit(frame).iloc[5], "invalid")
        sources, cdf = fit_lookup(frame, 2023)[(0, 29)]
        self.assertEqual(sources.tolist(), [[0, 0, 4]])
        self.assertEqual(sources.dtype, np.int8)
        self.assertEqual(sources.shape, (1, 3))
        self.assertEqual(cdf.dtype, np.float64)
        self.assertEqual(cdf[-1], 1.0)
        table = diagnostics(frame, 2023).set_index(["s", "item"])
        self.assertEqual(
            table.loc[(0, 29), ["train", "train_kunnari", "train_invalid", "train_evidence"]]
            .tolist(), [5, 5, 1, 1])
        self.assertEqual(table.loc[(0, 29), "status"], "supported")

    def test_support_and_order(self):
        frame = pd.concat(
            [
                verified([(0, 29, (0, 0, 4), 4)], year=2021),
                verified([(3, 62, (0, 0, 4), 5), (1, 54, (0, 0, 4), 5)], year=2022),
                verified([(0, 29, (0, 0, 4), 1)], year=2022),
                plain([(3, 13, (4, 0, 2), 3), (3, 13, (4, 0, 1), 1), (0, 1, (4, 0, 0), 5)]),
                plain([(0, 29, (0, 0, 4), 2)], valid=False, evidence="contradicted"),
            ],
            ignore_index=True,
        )
        lookup = fit_lookup(frame, 2023)
        self.assertEqual(set(lookup), {(0, 29), (3, 62), (1, 54), (0, 1)})
        for key in [(0, 29), (3, 62), (1, 54)]:
            sources, cdf = lookup[key]
            self.assertEqual(sources.tolist(), [[0, 0, 4]])
            self.assertEqual(
                (sources.dtype, sources.shape, cdf.dtype), (np.int8, (1, 3), np.float64)
            )
            self.assertEqual(cdf.tolist(), [1.0])
        # Ordinary transitions are unchanged by the kunnari rows and columns.
        bare = frame.drop(columns=["kunnari", "marker", "technical", "evidence"])
        ordinary = bare[~bare.s.isin([0, 3, 1]) | bare.item.isin([1, 13])]
        reference = fit_lookup(ordinary, 2023)
        self.assertTrue(same(reference, {k: lookup[k] for k in reference}))
        self.assertEqual(fit_lookup(frame, 2022), {})
        # 2021 alone leaves (0, 29) sparse because of support, not evidence.
        table = diagnostics(frame, 2022).set_index(["s", "item"])
        self.assertEqual(table.loc[(0, 29), "status"], "sparse")
        self.assertEqual(table.loc[(0, 29), "train_evidence"], 0)
        table = diagnostics(frame, 2023).set_index(["s", "item"])
        self.assertEqual(table.loc[(0, 29), ["train", "train_evidence"]].tolist(), [5, 2])

    def test_future_evidence_ignored(self):
        past = pd.concat(
            [
                verified([(0, 29, (0, 0, 4), 3), (3, 62, (0, 0, 4), 5)], year=2023),
                verified([(0, 29, (0, 0, 4), 3)], year=2024),
                plain([(0, 1, (4, 0, 0), 5)], year=2024),
            ],
            ignore_index=True,
        )
        later = verified([(0, 29, (0, 0, 4), 6), (1, 54, (0, 0, 4), 6)], year=2025)
        frame = pd.concat([past, later], ignore_index=True)
        lookup = fit_lookup(frame, 2025)
        self.assertEqual(set(lookup), {(0, 29), (3, 62), (0, 1)})
        changed = frame.copy()
        future = changed.year >= 2025
        changed.loc[future, "kunnari"] = 7
        changed.loc[future, "evidence"] = "contradicted"
        changed.loc[future, "src3"] = 9
        changed.loc[future, "item"] = 4
        self.assertTrue(same(lookup, fit_lookup(changed, 2025)))
        self.assertTrue(same(lookup, fit_lookup(past, 2025)))
        self.assertIn((1, 54), fit_lookup(frame, 2026))
        with self.assertRaises(ValueError):
            fit_lookup(changed, 2026)

    def test_malformed_evidence(self):
        anomaly = [(0, 9, (4, 0, 0), 1)]
        cases = [
            (plain(anomaly), "malformed:conservation"),
            (plain(anomaly, technical=True), "malformed:conservation"),
            (rows(anomaly, kunnari=1, evidence="kunnari"), "malformed:kunnari"),
            (rows([(0, 29, (0, 0, 4), 1)], kunnari=2), "malformed:kunnari"),
            (rows([(0, 29, (0, 0, 4), 1)], kunnari=1, evidence="unaligned"), "malformed:kunnari"),
            (rows([(0, 1, (4, 0, 0), 1)], kunnari=0, evidence="kunnari"), "malformed:kunnari"),
            (rows([(0, 29, (0, 0, 4), 1)]), "malformed:unverified kunnari"),
        ]
        for frame, expected in cases:
            self.assertEqual(audit(frame).tolist(), [expected])
            with self.assertRaises(ValueError):
                fit_lookup(frame, 2023)
        # Missing column means no evidence; a missing value in a valid row is an error.
        self.assertEqual(audit(rows([(0, 29, (0, 0, 4), 1)], kunnari=1)).tolist(), ["complete"])
        with self.assertRaises(ValueError):
            audit(rows([(0, 29, (0, 0, 4), 1)], kunnari=np.nan))
        # Invalid rows are never inspected.
        self.assertEqual(audit(rows(anomaly, valid=False, kunnari=np.nan)).tolist(), ["invalid"])

    def test_cli_audit_by_evidence(self):
        frame = pd.concat(
            [
                verified([(0, 29, (0, 0, 4), 5)], year=2022),
                plain([(0, 1, (4, 0, 0), 5)], year=2022),
                plain([(0, 29, (0, 0, 4), 2)], year=2022, valid=False, evidence="unaligned"),
                plain([(0, 9, (4, 0, 0), 1)], year=2022, valid=False, technical=True),
                verified([(0, 29, (0, 0, 4), 1)], year=2023),
            ],
            ignore_index=True,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.csv"
            frame.to_csv(path, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(path), "--out", folder, "--years", "2023"])
            table = pd.read_csv(Path(folder) / "audit.csv")
            columns = ["year", "status", "evidence", "technical", "rows"]
            self.assertEqual(list(table.columns), columns)
            got = {tuple(r[:4]): r[4] for r in table.itertuples(index=False)}
            self.assertEqual(got, {
                (2022, "complete", "kunnari", False): 5,
                (2022, "complete", "none", False): 5,
                (2022, "invalid", "none", True): 1,
                (2022, "invalid", "unaligned", False): 2,
                (2023, "complete", "kunnari", False): 1,
            })
            folds = pd.read_csv(Path(folder) / "folds.csv")
            self.assertTrue((folds["keys"] == 2).all())
            support = pd.read_csv(Path(folder) / "transitions.csv").set_index(["s", "item"])
            self.assertEqual(support.loc[(0, 29), ["train_kunnari", "train_evidence", "test"]]
                             .tolist(), [5, 2, 1])
            frame.loc[len(frame) - 1, "kunnari"] = 0
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                main([str(path), "--out", folder, "--years", "2023"])


if __name__ == "__main__":
    unittest.main()
