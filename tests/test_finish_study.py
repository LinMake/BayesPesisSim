"""Integration checks with synthetic inputs only."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from pesisresearch import finish_study as study
from pesisresearch.conditional import finish_draw
from pesisresearch.runner_tracking import compile_lookup
from pesisresearch.scoring_finish import mix
from pesisresearch.second import synchronized


def sample():
    tags, records = [], []
    for year in range(2021, 2027):
        for i, (label, resolution) in enumerate([(0, "wound"), (1, "score"), (2, "hold")]):
            key = {
                "game_id": year,
                "year": year,
                "period": 0,
                "inning": 0,
                "turn": 0,
                "appearance": i + 1,
                "runner": 9,
                "batter": 5,
                "slot": 2,
                "s": 4,
                "usable": True,
            }
            tags.append(
                dict(
                    **key,
                    date=pd.Timestamp(year, 6, 1),
                    mask=4,
                    outs=0,
                    label=label,
                    confirmed=label < 2,
                    runs=int(label == 1),
                    t=24,
                )
            )
            records.append(
                dict(
                    **key,
                    origin=3,
                    state_batter=5,
                    start_mask=4,
                    runs=int(label == 1),
                    t=24,
                    outs_start=0,
                    isolated=True,
                    linked=True,
                    quarantined=False,
                    unaligned=False,
                    evidence="none",
                    normalized=True,
                    reason="",
                    attempt="confirmed" if label < 2 else "unknown",
                    resolution=resolution,
                    labels=";final=0",
                )
            )
    return pd.DataFrame(tags), pd.DataFrame(records)


class EvidenceTests(unittest.TestCase):
    def test_latest_completed_match_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("0_a", "0_b", "0_c", "0_d", "1_a"):
                folder = root / ("FinishStudy" + name)
                folder.mkdir()
                (folder / "forecasts.csv").touch()
                if name != "0_d":
                    (folder / "manifest.json").touch()
                if name != "0_c":
                    (folder / "2026_FinishContext.csv").touch()
            self.assertEqual(study.finish_parent(root, 0), root / "FinishStudy0_b")
            with self.assertRaises(ValueError):
                study.finish_parent(root, 2)

    def test_conflicts_and_pickoffs_stay_in_frozen_remainder(self):
        tags, records = sample()
        records.loc[0, "labels"] = "paloi kärpäsenä lukkarin toimesta;final=0"
        records.loc[1, "runner"] = pd.NA
        records.loc[3, "quarantined"] = True
        records.loc[4, "resolution"] = "out"
        d = study.classify(tags, records.drop(6))
        self.assertEqual(
            d.status.iloc[:7].tolist(),
            [
                "pickoff",
                "actor_or_state_conflict",
                "unconfirmed_tag",
                "unsafe_evidence",
                "tag_disagreement",
                "unconfirmed_tag",
                "missing_link",
            ],
        )
        self.assertTrue(d.success_y.iloc[:7].isna().all())
        self.assertTrue(d.attempt_y.iloc[:7].isna().all())
        self.assertEqual(len(tags), len(d))

    def test_folds_use_only_earlier_seasons(self):
        tags, records = sample()
        d = study.classify(tags, records)
        past, rates, grid = study.fold(d, 2023)
        self.assertEqual(past.year.max(), 2022)
        self.assertEqual(grid.support.iloc[0], 4)
        self.assertTrue((rates == 0.5).all())
        d.loc[d.year.ge(2023), "success_y"] = 0
        np.testing.assert_array_equal(study.fold(d, 2023)[1], rates)
        self.assertLess(study.fold(d, 2024)[1][0, 0], 0.5)
        self.assertTrue((study.fold(d[d.year.ge(2023)], 2023)[1] == -1).all())

    def test_role_pool_and_shared_destination(self):
        tags, records = sample()
        tags.loc[0, "slot"] = records.loc[0, "slot"] = 7
        d = study.classify(tags, records)
        past, _, _ = study.fold(d, 2023)
        states = tags[tags.year.lt(2023)]
        shares = study.partition(past, states)
        # One local wound vs two unconfirmed terminals, pooled prior 40 of each.
        self.assertAlmostEqual(shares[0, 0, 24, 0], 41 / 83)
        self.assertAlmostEqual(shares[1, 0, 24, 0], 0.5)
        self.assertEqual(shares[0, 0, 49, 1], 1)
        self.assertEqual(shares[:, 1:].sum(), 0)
        with self.assertRaises(ValueError):
            study.partition(past, states.assign(t=8))
        with self.assertRaises(ValueError):
            study.classify(pd.concat([tags, tags]), records)

    def test_extra_innings_and_missing_identifiers(self):
        tags, records = sample()
        tags.loc[0, "period"] = records.loc[0, "period"] = 2
        records.loc[1, "state_batter"] = 0
        d = study.classify(tags, records)
        self.assertEqual(d.status.iloc[0], "outside_regulation")
        self.assertEqual(d.status.iloc[1], "actor_or_state_conflict")
        tags.loc[0, "year"] = 2025
        with self.assertRaises(ValueError):
            study.classify(tags, records)

    def test_invalid_input_and_absent_evidence(self):
        tags, records = sample()
        for col, value in [("t", -1), ("runs", 5), ("outs", 3), ("slot", 1.5)]:
            with self.assertRaisesRegex(ValueError, "Invalid opportunity"):
                study.classify(tags.assign(**{col: value}), records)
        self.assertTrue(study.classify(tags, records.iloc[:0]).success_y.isna().all())
        records.loc[0, "runs"] = 1
        d = study.classify(tags, records)
        self.assertEqual(d.status.iloc[0], "actor_or_state_conflict")
        d = study.classify(tags.assign(runner=9.5), records.assign(runner=9.5))
        self.assertTrue(d.success_y.isna().all())

    def test_coverage_reconciles_separate_evidence_and_empty_strata(self):
        tags, records = sample()
        records.loc[0, "resolution"] = "score"
        records.loc[1, "quarantined"] = True
        records.loc[2, ["attempt", "resolution"]] = ["confirmed", "wound"]
        d = study.classify(tags, records)
        coverage = study.coverage(d)
        self.assertEqual(coverage.iloc[0].tolist(), [2021, 3, 2, 2, 1, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(
            coverage.starts,
            coverage.actor_only
            + coverage.tag_only
            + coverage.neither
            + coverage.disagree
            + coverage.eligible,
        )
        cells = study.observed_counts(d, [2023])
        self.assertEqual(len(cells), 48)
        self.assertEqual(cells.missing.sum(), 47)
        self.assertEqual(cells.starts.sum(), 3)
        self.assertEqual(cells.attempts.sum(), 2)

    def test_control_requires_order_and_exact_outputs(self):
        frame = pd.DataFrame(
            {"game_id": [12, 13], "prob": [0.53, 0.61], "home": [1.0, 2.0]}
        ).set_index("game_id")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "control.csv"
            frame.to_csv(path)
            study.verify_control(frame, path)
            for bad in (frame.iloc[::-1], frame.assign(home=[1, 2.001]), frame.iloc[:1]):
                with self.assertRaisesRegex(ValueError, "control"):
                    study.verify_control(bad, path)

    def test_event_command_on_parquet(self):
        tags, records = sample()
        with tempfile.TemporaryDirectory() as tmp:
            research = Path(tmp) / "research"
            for name, file, rows in [
                ("third", "opportunities", tags),
                ("RunnerOutcomes", "outcomes", records),
            ]:
                folder = research / (name + "_test")
                folder.mkdir(parents=True)
                rows.to_parquet(folder / (file + ".parquet"))
                (folder / "manifest.json").write_text("{}")
            result = subprocess.run(
                [sys.executable, "-m", "pesisresearch.finish_study"],
                env=dict(os.environ, PESIS_OUTPUT=tmp),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            (folder,) = research.glob("FinishStudy0_*")
            scores = pd.read_csv(folder / "events.csv")
            self.assertEqual(scores.n.tolist(), [2, 2, 2, 2, 8])
            np.testing.assert_allclose(scores.log_loss, np.log(2))
            self.assertFalse((folder / "forecasts.csv").exists())


class CouplingTests(unittest.TestCase):
    def setUp(self):
        # Shared failure/unknown bin, unequal skill acceptance and two scoring destinations.
        self.p = np.zeros(125)
        self.p[[8, 24, 25, 49]] = [0.2, 0.4, 0.2, 0.2]
        self.cdf = self.p.cumsum()
        self.skill = np.ones(125)
        self.skill[8] = self.skill[25] = 0.5
        self.shares = np.zeros((125, 2))
        self.shares[[8, 24], 0] = [1, 0.5]
        self.shares[[25, 49], 1] = 1

    def draw(self, item, q, label=0.1, flip=0.1, dest=0.1):
        return finish_draw(item, self.cdf, self.skill, self.shares, q, label, flip, dest)

    def test_fixed_attempt_and_endpoint_draws(self):
        self.assertEqual(self.draw(24, 1, label=0.7), (24, 0, 0, 0))
        self.assertEqual(self.draw(24, 1, dest=0.2), (25, 1, 1, 0))
        self.assertEqual(self.draw(24, 1, dest=0.4), (49, 1, 1, 0))
        self.assertEqual(self.draw(49, 0, dest=0.9999), (24, 1, 0, 0))
        self.assertEqual(self.draw(8, -1), (8, 1, 0, 0))
        self.shares[:, 1] = 0
        self.assertEqual(self.draw(8, 1), (8, 1, 0, 1))

    def test_coupling_matches_analytic_mixture_after_acceptance(self):
        mass = self.skill * self.p
        mass /= mass.sum()
        f, s = (self.shares * mass[:, None]).T
        other = mass - f - s
        cdfs = [(x / x.sum()).cumsum()[None, :] for x in (f, s, other)]
        for q in (0.0, 0.25, 0.5, 0.75, 1.0):
            expected = mix([[other.sum(), 0, f.sum(), s.sum()]], *cdfs, q)[0]
            actual = np.zeros(125)
            # Exact quadrature: halves for label/flip, thirds for destination.
            for item in np.flatnonzero(mass):
                for label in (0.25, 0.75):
                    for flip in (0.25, 0.75):
                        for dest in (1 / 6, 0.5, 5 / 6):
                            new, tried, _scored, missing = self.draw(item, q, label, flip, dest)
                            self.assertEqual(missing, 0)
                            self.assertEqual(tried, int(item != 24 or label < 0.5))
                            actual[new] += mass[item] / 12
            np.testing.assert_allclose(actual.cumsum(), expected, atol=1e-14)


class MatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = np.ones((4, 261, 24, 125))
        base[:, :, 0, :4] = 0  # open each half with a runner on third
        base[:, :, 4, :24] = 0
        base[:, :, 4, 24:49] = 0.5  # terminal failure or score
        cdf = np.zeros((4, 261, 6, 125))
        rate = np.full((4, 261, 6), 0.5)
        cls.mode = np.ones(2, np.int64)
        cls.args = (
            base,
            np.zeros((24, 9, 3)),
            np.ones((3, 9, 9)),
            np.zeros((2, 2, 13)),
            np.zeros((2, 2, 2)),
            cls.mode,
            np.full(2, 0.5),
            (cdf, cdf, rate, rate),
            np.full((2, 2, 12, 6), -1.0),
        )
        cls.shares = np.zeros((4, 3, 125, 2))
        cls.shares[:, 0, 24, 0] = cls.shares[:, 0, 49, 1] = 1
        cls.skill = np.ones((2, 2, 12, 24, 125), np.float32)
        cls.skill[:, :, :, 4, 24] = 0.25
        cls.matches = np.zeros((2, 2, 3, 12, 13))
        cls.tracking = compile_lookup({})

    def simulate(self, q=None, mode=1, offset=0, effects=None, batter_rates=None, runner_odds=None):
        self.mode[:] = mode
        return synchronized(
            100,
            2065,
            *self.args,
            target=4,
            audit=2,
            skills=self.skill,
            matchups=self.matches if effects is None else effects,
            tracking=self.tracking,
            offset=offset,
            finish=None if q is None else (self.shares, np.full((12, 3), float(q))),
            batter_rates=batter_rates,
            runner_odds=runner_odds,
        )

    def test_runner_grid(self):
        odds = np.ones((2, 2, 13))
        grid = np.full((2, 2, 12, 3), .61)
        neutral = self.simulate(.5, batter_rates=grid, runner_odds=odds)
        for a, b in zip(neutral, self.simulate(.5, batter_rates=grid)):
            np.testing.assert_array_equal(a, b)
        odds[0, 0, :12] = 1e-10
        odds[1, 1, :12] = 1e10
        result, counters = self.simulate(.5, batter_rates=grid, runner_odds=odds)
        self.assertGreater(result[0, 1], neutral[0][0, 1])
        self.assertLess(result[1, 2], neutral[0][1, 2])
        np.testing.assert_array_equal(counters[..., 134], neutral[1][..., 134])
        odds[..., 12] = 2.
        with self.assertRaises(ValueError):
            self.simulate(.5, runner_odds=odds)

    def test_runner_offsets_ignore_future(self):
        d = study.classify(*sample())
        before = study.runner_models(d, 2024)
        d.loc[d.year >= 2024, "success_y"] = 1
        after = study.runner_models(d, 2024)
        for name in before:
            np.testing.assert_array_equal(before[name]["delta"], after[name]["delta"])

    def test_batter_side_alignment_and_neutral_fallback(self):
        grid = np.full((2, 2, 12, 3), 0.53)
        for parent, neutral in zip(self.simulate(.53), self.simulate(.53, batter_rates=grid)):
            np.testing.assert_array_equal(parent, neutral)
        grid[:] = 0
        grid[0, 0] = grid[1, 1] = 1
        scores, slots = self.simulate(.53, batter_rates=grid)
        np.testing.assert_array_equal(scores[:, 1:3], [[8, 0], [0, 8]])
        self.assertTrue((slots[..., 134].sum(2) == 8).all())
        grid[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.simulate(.53, batter_rates=grid)

    def test_disabled_and_audited_baseline_are_bit_identical(self):
        scores, slots = self.simulate()
        audited, counters = self.simulate(-1)
        np.testing.assert_array_equal(scores, audited)
        np.testing.assert_array_equal(slots, counters[..., :133])
        self.assertTrue((counters[..., 136] == 0).all())
        self.assertTrue((counters[..., 133].sum(2) == 8).all())

    def test_enabled_regulation_and_extra_inning_isolation(self):
        for q in (0, 1):
            scores, counters = self.simulate(q)
            np.testing.assert_array_equal(scores[:, 1:3], np.full((2, 2), 8 * q))
            self.assertTrue((counters[..., 134].sum(2) == 8).all())
            self.assertTrue((counters[..., 135].sum(2) == 8 * q).all())
            np.testing.assert_array_equal(self.simulate(mode=2)[0], self.simulate(q, mode=2)[0])

    def test_driver_roundtrip_with_frozen_match_engine(self):
        # Standard engine reads only these three private tables after fixture selection.
        # Patch their roots and the fitted TrackRun2 inputs, leaving engine.run and
        # the compiled match generator in place.
        fixtures = pd.DataFrame({"game_id": [91, 92], "phase": 1, "year": 2024}).set_index(
            "game_id"
        )
        tracker = SimpleNamespace(
            tables={"Player": np.zeros((4, 192, 9, 3))},
            ids=None,
            players=None,
            rates_by_player=None,
            bg=None,
            mix=None,
            tilt=lambda name: self.matches,
            lookup=lambda year: self.tracking,
        )
        base, joker, skip, _, _, _, _, extra, weights = self.args
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(study, "TRIALS", 100),
            patch.object(study.engine, "REPLAY_DIR", Path(tmp)),
            patch.object(study.engine, "MODEL_DIR", Path(tmp)),
            patch.object(study.engine, "matches", return_value=fixtures),
            patch.object(study, "factors", return_value=self.skill),
        ):
            path = Path(tmp)
            pd.DataFrame(
                {
                    "game_id": fixtures.index,
                    "home": 0.0,
                    "away": 0.0,
                    "vh": 1.0,
                    "va": 1.0,
                    "cov": 0.0,
                }
            ).to_csv(path / "joint_season.csv", index=False)
            pd.DataFrame(
                np.zeros((4, 12)),
                index=pd.MultiIndex.from_product(
                    [fixtures.index, [1, 0]], names=["game_id", "side"]
                ),
            ).to_csv(path / "players.csv")
            pd.DataFrame(columns=["game_id", "period", "runs", "pairs"]).to_csv(
                path / "halves.csv", index=False
            )
            for q in (-1.0, 1.0):
                scores, counts = study.simulate(
                    2024,
                    fixtures,
                    0,
                    tracker,
                    (joker, skip, None, base),
                    extra,
                    weights,
                    self.shares,
                    np.full((12, 3), q),
                )
                self.assertEqual(counts.starts.sum(), 32)
                self.assertEqual(counts.attempts.sum(), 32)
                self.assertTrue(scores.index.equals(fixtures.index))
                if q < 0:
                    scores.to_csv(path / "control.csv")
                    study.verify_control(scores, path / "control.csv")
                    self.assertEqual(counts.changed.sum(), 0)
                else:
                    self.assertEqual(scores.home.sum(), 16)
                    self.assertEqual(counts.scores.sum(), 32)
                    self.assertGreater(counts.changed.sum(), 0)

    def test_reproducibility_and_conflicts(self):
        a, b = self.simulate(0.58)
        c, d = self.simulate(0.58)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        self.assertFalse(np.array_equal(a, self.simulate(0.58, offset=40_000_000)[0]))
        for bad in (1.1, np.nan, -0.5):
            with self.assertRaises(ValueError):
                self.simulate(bad)
        with self.assertRaises(ValueError):
            self.simulate(0.5, effects=np.ones_like(self.matches))
