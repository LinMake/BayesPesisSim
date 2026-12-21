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
        expect.add("funnel")
        self.assertEqual(names, expect)
        self.assertEqual(set(metrics.year.astype(str)), {"2023", "2024", "all"})

    def test_funnel(self):
        rows = [
            record("advance", appearance=1),
            record("out", appearance=2),
            record("hold", appearance=3, isolated=False),
            record("unresolved", appearance=4, quarantined=True),
            record("hold", appearance=5),
            record("out", appearance=6, linked=False, year=np.nan, outs=np.nan),
            record("score", appearance=7, origin=2, year=2025),
            record("out", appearance=8, origin=2, year=2025, isolated=False, state_batter=9),
        ]
        records = pd.DataFrame(rows)
        f = ja.funnel(records)
        self.assertEqual(list(f.columns), ["year", "origin", "step", "sequential", "overlapping",
                                           "remaining"])
        steps = ["total", *ja.REASONS, "kept"]
        for _, g in f.groupby(["year", "origin"], dropna=False):
            g = g[~g.step.str.contains(":")]
            self.assertEqual(g.step.tolist(), steps)
            seq = g.set_index("step").sequential
            self.assertEqual(seq[ja.REASONS].sum() + seq["kept"], seq["total"])
            self.assertTrue((g.overlapping >= g.sequential).all())
        a = f[(f.year == 2024) & (f.origin == 1)].set_index("step")
        self.assertEqual(a.loc["total", "sequential"], 5)
        self.assertEqual(a.loc["multi_runner", "sequential"], 1)
        self.assertEqual(a.loc["quarantined", "sequential"], 1)
        self.assertEqual(a.loc["unresolved", "sequential"], 0)
        self.assertEqual(a.loc["unresolved", "overlapping"], 1)
        self.assertEqual(a.loc["hold", "sequential"], 1)
        self.assertEqual(a.loc["hold", "overlapping"], 2)
        self.assertEqual(a.loc["kept", "remaining"], 2)
        self.assertEqual(a.loc["hold", "remaining"], 2)
        b = f[(f.year == 2025) & (f.origin == 2)].set_index("step")
        self.assertEqual(b.loc["batter_mismatch", "overlapping"], 1)
        self.assertEqual(b.loc["batter_mismatch", "sequential"], 0)
        nan = f[f.year.isna()].set_index("step")
        self.assertEqual(nan.loc["not_linked", "sequential"], 1)
        self.assertEqual(nan.loc["invalid_context", "overlapping"], 1)
        # The funnel's sequential counts are adapt's exclusions.
        frame, counts = ja.adapt(records)
        seq = f[f.step.isin(ja.REASONS + ["kept"]) & f.sequential.gt(0)]
        self.assertEqual(
            seq.groupby("step").sequential.sum().to_dict(),
            counts.groupby("reason").n.sum().to_dict(),
        )
        self.assertEqual(len(frame), f[f.step.eq("kept")].sequential.sum())
        self.assertEqual(ja.reasons(records).reason.value_counts().to_dict(),
                         counts.groupby("reason").n.sum().to_dict())

    def test_unknown_flags_are_excluded(self):
        rows = [record("advance", appearance=i) for i in range(1, 7)]
        records = pd.DataFrame(rows)
        base, _ = ja.adapt(records)
        noisy = records.assign(
            note="free text",
            attempt="confirmed",
            unaligned=[True, False, False, False, False, False],
            reason="",
            kunnari_ambiguous=[False, True, False, False, False, False],
            batter_change=[None, None, "id 5 -> 6", None, None, None],
            attribution_flag=[0, 0, 0, 1, 0, 0],
        )
        noisy.loc[4, "reason"] = "kunnari_attribution"
        frame, counts = ja.adapt(noisy)
        self.assertEqual(len(base), 6)
        self.assertEqual(frame.appearance.tolist(), [1, 6])
        self.assertEqual(counts.set_index("reason").n.to_dict(), dict(kept=2, flagged=4))
        f = ja.funnel(noisy).set_index("step")
        expect = dict(kunnari_ambiguous=1, batter_change=1, attribution_flag=1, reason=1)
        for c, n in expect.items():
            self.assertEqual(f.loc[f"flagged:{c}", "overlapping"], n)
        self.assertNotIn("flagged:note", f.index)
        self.assertEqual(f.loc["flagged", "sequential"], 4)
        # A reason on an unresolved row is the usual unresolved explanation, not a flag.
        plain = pd.DataFrame([record("unresolved", reason="disappeared")])
        self.assertEqual(ja.adapt(plain)[1].reason.tolist(), ["unresolved"])

    def test_verified_kunnari_and_round_two_columns(self):
        # Columns of runner_outcomes 9666902: a runner scoring alongside a verified kunnari is
        # an accepted play and is kept; batter changes and contradictions arrive quarantined.
        audit = dict(marker=True, kunnari=1, evidence="kunnari", batters=1, labels="eteni;final=0",
                     reason="", attempt="confirmed", unaligned=False, third_out=False)
        rows = [
            record("score", appearance=1, **audit),
            record("advance", appearance=2, **dict(audit, marker=False, kunnari=0,
                                                   evidence="none")),
            record("unresolved", appearance=3, quarantined=True,
                   **dict(audit, kunnari=0, evidence="contradicted",
                          reason="kunnari_contradicted")),
            record("unresolved", appearance=4, quarantined=True,
                   **dict(audit, marker=False, kunnari=0, evidence="none", batters=2,
                          reason="batter_changed")),
            record("unresolved", appearance=5, origin=2,
                   **dict(audit, kunnari=0, evidence="unaligned", reason="run_shortfall")),
        ]
        records = pd.DataFrame(rows).astype(dict(kunnari="int8", batters="int8"))
        frame, counts = ja.adapt(records)
        self.assertEqual(frame.appearance.tolist(), [1, 2])
        self.assertEqual(frame.outcome.tolist(), [1, 1])
        self.assertEqual(counts.groupby("reason").n.sum().to_dict(),
                         dict(kept=2, quarantined=2, unresolved=1))
        f = ja.funnel(records)
        a = f[f.origin.eq(1)].set_index("step")
        self.assertEqual(a.loc["quarantined:kunnari_contradicted", "overlapping"], 1)
        self.assertEqual(a.loc["quarantined:batter_changed", "overlapping"], 1)
        self.assertEqual(a.loc["flagged:batters", "overlapping"], 1)
        self.assertEqual(a.loc["flagged", "sequential"], 0)
        self.assertEqual(a.loc["evidence:contradicted", "overlapping"], 1)
        b = f[f.origin.eq(2)].set_index("step")
        self.assertEqual(b.loc["unresolved:run_shortfall", "overlapping"], 1)
        self.assertEqual(b.loc["evidence:unaligned", "overlapping"], 1)

    def test_common_rows(self):
        frame, _ = crossed(9, years=range(2022, 2026), per_year=300)
        frame = frame.assign(period=0, inning=1, turn=0, appearance=np.arange(len(frame)))
        before = frame.iloc[30:].copy()
        after = frame.drop(frame.index[-20:]).copy()
        after.loc[after.index[40:45], "outcome"] = 1 - after.loc[after.index[40:45], "outcome"]
        after.loc[after.index[50], "batter"] = 1019 if after.batter.iloc[50] != 1019 else 1000
        sub, report = ja.common(after, before)
        self.assertEqual(len(sub), len(frame) - 50)
        self.assertEqual(report.common.sum(), len(sub))
        self.assertEqual(report.only_export.sum(), 30)
        self.assertEqual(report.only_other.sum(), 20)
        self.assertEqual(report.export.sum(), len(after))
        self.assertEqual(report.other.sum(), len(before))
        self.assertEqual(report.outcome_changed.sum(), 5)
        self.assertEqual(report.batter_id_changed.sum(), 1)
        by_year = report.groupby("year")[["only_export", "only_other"]].sum()
        self.assertEqual(by_year.index.tolist(), [2022, 2023, 2024, 2025])
        self.assertEqual(by_year.only_export.tolist(), [30, 0, 0, 0])
        self.assertEqual(by_year.only_other.tolist(), [0, 0, 0, 20])
        # A key list with other dtypes selects the same rows.
        keys = before[ja.ROW].astype(str)
        sub2, report2 = ja.common(after, keys)
        floats = before.assign(batter=before.batter.astype(float), game_id=before.game_id * 1.0)
        self.assertEqual(ja.common(after, floats)[1].batter_id_changed.sum(), 1)
        pd.testing.assert_frame_equal(sub, sub2)
        self.assertNotIn("outcome_changed", report2)
        # Models are scored on identical rows for both exports.
        a = ja.evaluate(ja.common(before, after)[0], years=[2024, 2025], compare=False)
        b = ja.evaluate(sub, years=[2024, 2025], compare=False)
        pd.testing.assert_series_equal(a["metrics"].n, b["metrics"].n)
        with self.assertRaises(ValueError):
            ja.common(after, pd.concat([keys, keys]))

    def test_transitions(self):
        old = pd.DataFrame([record("advance", appearance=i) for i in range(1, 5)])
        new = old.copy()
        new.loc[0, "quarantined"] = True
        new.loc[1, "kunnari_ambiguous"] = True
        new = new.drop(index=3)
        new = pd.concat([new, pd.DataFrame([record("out", appearance=9)])])
        t = ja.transitions(new, old).set_index(["reason_export", "reason_other"]).n
        self.assertEqual(t[("quarantined", "kept")], 1)
        self.assertEqual(t[("flagged", "kept")], 1)
        self.assertEqual(t[("kept", "kept")], 1)
        self.assertEqual(t[("absent", "kept")], 1)
        self.assertEqual(t[("kept", "absent")], 1)
        self.assertEqual(t.sum(), 5)

    def test_cli_common_with(self):
        frame, _ = crossed(10, years=range(2022, 2025), per_year=300)
        res = np.where(frame.outcome == 1, "advance", "out")
        records = frame.drop(columns=["ctx", "outcome"]).assign(
            period=0, inning=1, turn=0, appearance=np.arange(len(frame)), resolution=res,
            quarantined=False, isolated=True, linked=True, usable=True,
            state_batter=frame.batter,
        )
        after = records.assign(batter_changed=False)
        after.loc[after.index[:25], "batter_changed"] = True
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old.parquet", Path(tmp) / "new.parquet"
            records.to_parquet(old, index=False)
            after.to_parquet(new, index=False)
            out = Path(tmp) / "out"
            ja.main(["--export", str(new), "--common-with", str(old), "--first", "2023",
                     "--last", "2024", "--out", str(out), "--no-marginal"])
            names = {p.stem for p in out.glob("*.csv")}
            report = pd.read_csv(out / "common.csv")
            moves = pd.read_csv(out / "transitions.csv")
            funnel = pd.read_csv(out / "funnel.csv")
            keys = Path(tmp) / "keys.csv"
            records[ja.ROW].iloc[100:].to_csv(keys, index=False)
            ja.main(["--export", str(old), "--common-with", str(keys), "--first", "2023",
                     "--last", "2024", "--out", str(out), "--no-marginal"])
            keyed = pd.read_csv(out / "common.csv")
        self.assertTrue({"funnel", "common", "transitions", "exclusions"} <= names)
        self.assertEqual(report.only_other.sum(), 25)
        self.assertEqual(report.only_export.sum(), 0)
        moves = moves.groupby(["reason_export", "reason_other"]).n.sum()
        self.assertEqual(moves[("flagged", "kept")], 25)
        self.assertEqual(moves.sum(), len(records))
        self.assertEqual(funnel[funnel.step.eq("flagged:batter_changed")].overlapping.sum(), 25)
        self.assertEqual(keyed.only_export.sum(), 100)


if __name__ == "__main__":
    unittest.main()
