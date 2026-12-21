import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from pesisresearch import joint_advance as ja


def crossed(seed=0, years=range(2019, 2027), per_year=1200, collinear=False):
    """Deterministic crossed batter x runner x pitcher x defense rows with known effects."""
    rng = np.random.default_rng(seed)
    n = len(years) * per_year
    truth = dict(
        batter=pd.Series(np.linspace(-1, 1, 20), index=1000 + np.arange(20)),
        runner=pd.Series(np.linspace(1.2, -1.2, 20), index=2000 + np.arange(20)),
        pitcher=pd.Series(np.linspace(-0.8, 0.8, 8), index=500 + np.arange(8)),
        opp=pd.Series(np.linspace(0.6, -0.6, 8), index=[f"T{i}" for i in range(8)]),
    )
    team = rng.integers(8, size=n)
    frame = pd.DataFrame(
        dict(
            year=np.repeat(list(years), per_year),
            game_id=np.arange(n) // 20,
            origin=1 + np.arange(n) % 3,
            outs=rng.integers(3, size=n),
            slot=1 + rng.integers(12, size=n),
            batter=1000 + rng.integers(20, size=n),
            runner=2000 + rng.integers(20, size=n),
            pitcher=500 + (team if collinear else rng.integers(8, size=n)),
            opp=np.array([f"T{i}" for i in range(8)])[team],
        )
    )
    frame["ctx"] = frame.outs * 12 + frame.slot - 1
    eta = 0.2 - 0.3 * frame.outs
    for c, t in truth.items():
        eta = eta + frame[c].map(t)
    frame["outcome"] = (rng.random(n) < expit(eta)).astype(int)
    return frame, truth


def record(resolution, **kw):
    row = dict(
        game_id=1, period=0, inning=1, turn=0, appearance=1, origin=1, runner=11,
        resolution=resolution, quarantined=False, isolated=True, linked=True, year=2024,
        outs=1, slot=3, pitcher=7, opp="X", usable=True, batter=5, state_batter=5,
    )
    row.update(kw)
    return row


class JointAdvanceTests(unittest.TestCase):
    def test_direction_recovery(self):
        frame, truth = crossed()
        model = ja.fit(frame[(frame.origin == 1) & (frame.year < 2026)])
        self.assertTrue(model["converged"])
        for c, t in truth.items():
            est = model["coef"][c].reindex(t.index)
            self.assertGreater(np.corrcoef(est, t)[0, 1], 0.8, c)
            strong = t.abs() >= 0.6
            np.testing.assert_array_equal(np.sign(est[strong]), np.sign(t[strong]))
        # Centred blocks: row-weighted mean zero.
        for c, coef in model["coef"].items():
            self.assertAlmostEqual(float(coef @ model["count"][c]), 0, places=8)

    def test_shrinkage_for_rare_ids(self):
        frame, _ = crossed(1)
        train = frame[(frame.origin == 2) & (frame.year < 2026)].copy()
        common = train.runner == 2000
        rare = train.index[~common][:2]
        train.loc[rare, "runner"] = 9999
        train.loc[rare, "outcome"] = 1
        model = ja.fit(train)
        effect, sd = model["coef"]["runner"], model["sd"]["runner"]
        self.assertGreater(effect[2000], effect[9999])
        self.assertLess(abs(effect[9999]), 0.25)
        self.assertGreater(sd[9999], sd[2000])

    def test_row_order_invariance(self):
        frame, _ = crossed(2)
        train = frame[(frame.origin == 3) & (frame.year < 2025)]
        a = ja.fit(train)
        b = ja.fit(train.sample(frac=1, random_state=3))
        self.assertAlmostEqual(a["intercept"], b["intercept"], places=5)
        for c in a["coef"]:
            np.testing.assert_allclose(a["coef"][c], b["coef"][c], atol=1e-5)
        test = frame[frame.year == 2025]
        np.testing.assert_allclose(ja.predict(a, test), ja.predict(b, test), atol=1e-6)

    def test_no_held_out_leakage(self):
        frame, _ = crossed(3)
        changed = frame.copy()
        later = changed.year >= 2024
        changed.loc[later, "outcome"] = 1 - changed.loc[later, "outcome"]
        changed.loc[changed.year > 2024, "runner"] = 7777
        a, *_ = ja.forecast(frame, 2024, 1)
        b, fits, rates, _ = ja.forecast(changed, 2024, 1)
        for name in ja.MODELS + ["Marginal"]:
            np.testing.assert_allclose(a[name], b[name])
        self.assertEqual(fits[0]["n"], ((frame.origin == 1) & (frame.year < 2024)).sum())
        self.assertEqual(rates["unseen_runner"], 0)

    def test_zero_history(self):
        frame, _ = crossed(4)
        with self.assertRaises(ValueError):
            ja.fit(frame.iloc[:0])
        model = ja.fit(frame[frame.year < 2026])
        new = frame[frame.year == 2026].head(5).assign(batter=1, runner=2, pitcher=3, opp="new")
        base = model["intercept"] + model["coef"]["ctx"].reindex(new.ctx).to_numpy()
        np.testing.assert_allclose(ja.predict(model, new), expit(base))
        self.assertEqual(ja.unseen(model, new)["runner"], 1.0)
        result = ja.evaluate(frame[frame.year >= 2023], years=[2023, 2024], compare=False)
        self.assertEqual(set(result["skipped"].year), {2023})
        self.assertEqual(set(result["metrics"].year.astype(str)), {"2024", "all"})

    def test_collinear_pitcher_and_defense(self):
        frame, truth = crossed(5, collinear=True)
        model = ja.fit(frame[(frame.origin == 1) & (frame.year < 2026)])
        self.assertTrue(model["converged"])
        pitch = model["coef"]["pitcher"].to_numpy()
        opp = model["coef"]["opp"].reindex([f"T{i}" for i in range(8)]).to_numpy()
        share = ja.SCALES["pitcher"] ** 2 / (ja.SCALES["pitcher"] ** 2 + ja.SCALES["opp"] ** 2)
        np.testing.assert_allclose(pitch, share / (1 - share) * opp, atol=1e-3)
        total = truth["pitcher"].to_numpy() + truth["opp"].to_numpy()
        self.assertGreater(np.corrcoef(pitch + opp, total)[0, 1], 0.8)

    def test_convergence_failure_raises(self):
        frame, _ = crossed(6)
        with self.assertRaises(ValueError):
            ja.fit(frame, maxiter=1)
        self.assertFalse(ja.fit(frame, maxiter=1, strict=False)["converged"])

    def test_identical_folds_and_metrics(self):
        frame, _ = crossed(7)
        result = ja.evaluate(frame, years=[2025, 2026], bins=5)
        m = result["metrics"]
        self.assertEqual(set(m.model), set(ja.MODELS + ["Marginal"]))
        self.assertEqual(m.groupby(["year", "origin"]).n.nunique().max(), 1)
        self.assertTrue(result["fits"].converged.all())
        self.assertTrue({"unseen_batter", "unseen_ctx", "train", "test"} <= set(result["coverage"]))
        full = m[m.model.eq("Defense") & m.year.eq("all")].log_loss
        base = m[m.model.eq("Context") & m.year.eq("all")].log_loss
        self.assertTrue((full.to_numpy() < base.to_numpy()).all())
        row, _ = ja.score(np.ones(4), np.full(4, 0.7))
        self.assertTrue(np.isnan(row["auc"]) and np.isfinite(row["log_loss"]))
        row, curve = ja.score([], [])
        self.assertEqual(row["n"], 0)
        self.assertIsNone(curve)

    def test_adapter(self):
        rows = [
            record("advance", appearance=1),
            record("score", appearance=2, origin=3),
            record("out", appearance=3),
            record("wound", appearance=4),
            record("hold", appearance=5),
            record("unresolved", appearance=6),
            record("advance", appearance=7, quarantined=True),
            record("advance", appearance=8, isolated=False),
            record("out", appearance=9, linked=False, year=np.nan),
            record("out", appearance=10, state_batter=6),
            record("out", appearance=11, pitcher=np.nan),
            record("out", appearance=12, usable=False),
        ]
        frame, counts = ja.adapt(pd.DataFrame(rows))
        self.assertEqual(frame.outcome.tolist(), [1, 1, 0, 0])
        self.assertEqual(list(frame.columns[: len(ja.COLUMNS)]), ja.COLUMNS)
        self.assertEqual(frame.ctx.iloc[0], 1 * 12 + 3 - 1)
        n = counts.groupby("reason").n.sum()
        expect = dict(
            kept=4, hold=1, unresolved=1, quarantined=1, multi_runner=1, not_linked=1,
            batter_mismatch=1, missing_id=1, not_usable=1,
        )
        self.assertEqual(n.to_dict(), expect)
        with self.assertRaises(ValueError):
            ja.adapt(pd.DataFrame([record("advanced")]))
        with self.assertRaises(ValueError):
            ja.adapt(pd.DataFrame(rows).drop(columns="opp"))

    def test_cli_on_local_export(self):
        frame, _ = crossed(8, years=range(2022, 2025), per_year=300)
        res = np.where(frame.outcome == 1, "advance", "out")
        records = frame.drop(columns=["ctx", "outcome"]).assign(
            period=0, inning=1, turn=0, appearance=np.arange(len(frame)), resolution=res,
            quarantined=False, isolated=True, linked=True, usable=True,
            state_batter=frame.batter,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.parquet"
            records.to_parquet(path, index=False)
            ja.main(["--export", str(path), "--first", "2023", "--last", "2024", "--out", tmp])
            names = {p.stem for p in Path(tmp).glob("*.csv")}
            metrics = pd.read_csv(Path(tmp) / "metrics.csv")
        expect = {"metrics", "calibration", "fits", "coverage", "effects", "skipped", "exclusions"}
        self.assertEqual(names, expect)
        self.assertEqual(set(metrics.year.astype(str)), {"2023", "2024", "all"})


if __name__ == "__main__":
    unittest.main()
