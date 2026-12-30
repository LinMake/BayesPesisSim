"""Exercise the residual report through publisher rendering with synthetic data only."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import residual, workflow as w
import publish


def evaluate(metric, year, games, outcomes, baseline, candidate):
    """Match the private evaluator's interface, replacing bootstrap with a point interval."""
    def loss(p):
        return -np.log(np.where(outcomes, p, 1 - p)).mean()

    base, plus = loss(baseline), loss(candidate)
    delta = plus - base
    return dict(metric=metric, year=year, n=len(games), games=len(np.unique(games)),
                base=base, plus=plus, delta=delta, lo=delta, hi=delta,
                brier_base=((outcomes-baseline)**2).mean(),
                brier_plus=((outcomes-candidate)**2).mean())


def synthetic_report():
    # Keep the production validation sizes. The last 7,769 rows have no mask history.
    years = np.repeat([2023, 2024, 2025, 2026], [22717, 23934, 23617, 23368])
    idx = np.arange(len(years))
    slots = np.repeat([3, 1, 2, 4], [12879, 31346, 41642, 7769])
    history = pd.DataFrame(dict(year=2022, batter=1, mask=2, role_slot=[1, 2],
                                tag=[1, 0], Execution=.5))
    frame = pd.DataFrame(dict(year=years, game_id=idx % 898, tag=idx % 2, role_slot=slots,
                              batter=np.where(slots == 4, 2, 1), mask=2,
                              size=np.where(slots == 4, np.nan, 31),
                              same=np.select([slots == 1, slots == 2], [1, 30], default=np.nan),
                              Execution=.5, CountOnly=.5, RoleAware=.5))
    target = residual.corrected(history, frame)
    labels = ["all", "2023", "2024", "2025", "2026", "role_new", "role_few", "role_established"]
    frozen = pd.DataFrame([dict(year=y, metric=m, reference="base", plus=np.log(2))
                           for y in labels for m in ("Execution", "CountOnly", "RoleAware")])
    return residual.summarize(target, evaluate, frozen)


class ResidualPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = synthetic_report()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        env = patch.multiple(w, ROOT=root, QUEUE=root/"outputs/ready", LAB=root/"lab")
        env.start()
        self.addCleanup(env.stop)
        self.rid = "Residual_20260101T120000Z"
        self.folder = w.source("residual")/self.rid
        self.folder.mkdir(parents=True)
        self.path = self.folder/"comparison.csv"
        self.report.to_csv(self.path, index=False)
        self.hashes = {"context.py": "a"*64, "residual.py": "b"*64}
        inputs = patch.object(w, "residual_inputs", return_value=self.hashes)
        inputs.start()
        self.addCleanup(inputs.stop)
        pd.DataFrame(self.hashes.items(), columns=["file","sha256"]).to_csv(
            self.folder/"inputs.csv", index=False)

    def test_prepare_select_render(self):
        row = w.validate(self.folder, "residual")
        self.assertEqual(len(self.report), 32)
        self.assertEqual((row["year"], row["reference"], int(row["adjusted"])),
                         ("all", "Execution", 31346 + 41642))
        w.prepare(self.rid)
        name, _, folder, selected, meta = publish.select(None)
        self.assertEqual(selected, row)
        self.assertEqual(meta["inputs_sha256"], w.sha(folder/"inputs.csv"))
        (w.ROOT/"EXPERIMENTS.csv").write_text(",".join(w.FIELDS)+"\n")
        (w.ROOT/"PROJECT_STATUS.md").write_text("<!-- run-start -->\n<!-- run-end -->\n")
        (folder/"private.csv").write_text("private fixture")
        files = publish.files_for(name, folder, selected, meta)
        prefix = f"results/{self.rid}/"
        self.assertEqual(set(files), {"PROJECT_STATUS.md", "EXPERIMENTS.csv",
                                     prefix+"comparison.csv", prefix+"receipt.json"})
        self.assertEqual(json.loads(files[prefix+"receipt.json"]), meta)
        self.assertIn("vs Execution", files["PROJECT_STATUS.md"])
        header, entry = csv.reader(io.StringIO(files["EXPERIMENTS.csv"]))
        self.assertEqual(header, w.FIELDS)
        self.assertEqual(entry, publish.registry_row(self.rid, name, selected))
        self.assertEqual(entry[:6], [self.rid,"residual","opportunities","Residual","strength=30","93636"])
        self.assertEqual(entry[8:10], ["", ""])
        self.assertIn("vs Execution", entry[-1])

    def test_new_role_must_retain_execution(self):
        bad = self.report.copy()
        bad.loc[bad.year == "role_new", "adjusted"] = 1
        bad.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "New role lost baseline"):
            w.prepare(self.rid)

    def test_missing_reference(self):
        self.report.iloc[:-1].to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "Incomplete comparisons"):
            w.prepare(self.rid)

    def test_source_change_after_collection(self):
        w.prepare(self.rid)
        self.hashes["context.py"] = "c"*64
        with self.assertRaisesRegex(ValueError, "Residual inputs changed"):
            publish.select(self.rid)

    def test_result_change_after_collection(self):
        w.prepare(self.rid)
        self.report.iloc[::-1].to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "Prepared files have changed"):
            publish.select(self.rid)
