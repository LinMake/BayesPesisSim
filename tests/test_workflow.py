"""Synthetic fixtures only. The integration test pushes to a disposable local bare repo."""
import csv
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import publish
from experiments import workflow as w


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root = base/"checkout"
        self.root.mkdir()
        self.lab = base/"lab"
        self.rid = "Partial_20260101T120000Z"
        self.folder = self.lab/"partial_pool"/self.rid
        self.folder.mkdir(parents=True)
        self.queue = self.root/"outputs/ready"
        settings = patch.multiple(w, ROOT=self.root, LAB=self.lab, QUEUE=self.queue)
        settings.start()
        self.addCleanup(settings.stop)
        self.table = self.folder/"comparison.csv"
        with self.table.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(w.COMPARISON.split(","))
            for group,n in zip(("all","2023","2024","2025","2026","role_new","role_few",
                                "role_established"),(93636,22717,23934,23617,23368,12879,31346,41642)):
                for ref in ("RoleAware","CountOnly","Execution"):
                    writer.writerow(["Partial",group,n,200,.65,.64,-.01,-.02,0,.24,.23,ref,.5])
        with (self.folder/"inputs.csv").open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file","sha256"])
            for name in ("pooling.py","compare.py","execution26_conditional.py","context.py",
                         "split_effects.csv","role_counts.csv","role_events.csv"):
                path = (self.folder.parent if name in ("pooling.py","compare.py") else
                        self.lab/"player_context")/name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"test")
                writer.writerow([name,hashlib.sha256(b"test").hexdigest()])

    def test_bad_id(self):
        with self.assertRaises(ValueError):
            w.prepare("../invalid")

    def test_changed_input(self):
        (self.folder.parent/"compare.py").write_text("different")
        with self.assertRaisesRegex(ValueError,"Changed input"):
            w.prepare(self.rid)

    def test_changed_table(self):
        w.prepare(self.rid)
        self.table.write_text(self.table.read_text().replace("-0.02","-0.03"))
        with self.assertRaisesRegex(ValueError,"changed"):
            publish.select(self.rid)

    def test_private_column(self):
        self.table.write_text(self.table.read_text().replace("alpha","player_id"))
        with self.assertRaisesRegex(ValueError,"columns"):
            w.prepare(self.rid)

    def test_duplicate_row(self):
        lines = self.table.read_text().splitlines()
        lines[-1] = lines[-2]
        self.table.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError,"repeated"):
            w.prepare(self.rid)

    def test_no_snapshot(self):
        with patch.object(w,"invoke"), self.assertRaisesRegex(ValueError,"exactly one"):
            w.launch("partial")

    def test_launch_collects_one_new_run(self):
        target = self.folder.with_name("Partial_20260202T120000Z")
        def fake_run(name, action):
            self.assertEqual((name,action),("partial","run"))
            target.mkdir()
            for item in self.folder.iterdir():
                (target/item.name).write_bytes(item.read_bytes())
        with patch.object(w,"invoke",side_effect=fake_run):
            w.launch("partial")
        self.assertEqual(publish.select(None)[2],target)

    def test_role_ledger(self):
        models = ["TrackRun2","FinishRunner","RoleAware","CountOnly"]
        summary = [dict(zip(w.SUMMARY.split(","),
                       [m,"0.54","0.18","2","1","2","3","4","0.4","-100","2","-100"]))
                   for m in models]
        sensitivity = [dict(model=m,edge=str(edge),year=year,bets="2",profit=profit)
                       for m in models+["Execution"]
                       for edge in (.08,.09,.095,.1,.105,.11,.12)
                       for year,profit in [("2025","1"),("2026","2"),("all","4")]]
        self.assertEqual(w.validate_role(summary,sensitivity)["model"],"RoleAware")
        summary[1]["reset"]="99"
        with self.assertRaisesRegex(ValueError,"Annual sum"):
            w.validate_role(summary,sensitivity)

    def test_local_publication(self):
        bare = self.root.parent/"local.git"
        # Restrict Git transport to local files even when user Git settings rewrite URLs.
        with patch.dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_GLOBAL=os.devnull):
            w.git("init","-q","-b","main")
            w.git("config","user.name","Workflow test")
            w.git("config","user.email","test@example.invalid")
            w.git("init","--bare","-q","-b","main",str(bare))
            w.git("remote","add","origin",str(bare))
            (self.root/".gitignore").write_text("outputs/\n")
            (self.root/"PROJECT_STATUS.md").write_text("<!-- run-start -->\n<!-- run-end -->\n")
            (self.root/"EXPERIMENTS.csv").write_text(",".join(w.FIELDS)+"\n")
            w.git("add","PROJECT_STATUS.md","EXPERIMENTS.csv",".gitignore")
            w.git("commit","-qm","fixture")
            w.git("push","origin","main")
            head = w.git("rev-parse","HEAD")
            private = self.folder/"raw.csv"
            private.write_text("must stay private")
            w.prepare(self.rid)
            with self.assertRaisesRegex(ValueError,"destination"):
                publish.publish(dry=True)
            real_git = w.git

            def local_git(*args, **kwargs):
                if args[:2] == ("remote","get-url"):
                    return "https://github.com/LinMake/BayesPesisSim.git"
                return real_git(*args,**kwargs)

            with patch.object(w,"git",local_git):
                dirty = self.root/"personal.txt"
                dirty.write_text("local edits")
                with self.assertRaisesRegex(ValueError,"edits"):
                    publish.publish(dry=True)
                dirty.unlink()
                publish.publish(dry=True)
                self.assertFalse(w.git("branch","--list","results/*"))
                publish.publish()
                with self.assertRaises(ValueError):
                    publish.publish()
            self.assertEqual(w.git("rev-parse","HEAD"),head)
            self.assertEqual(w.git("rev-parse","main",cwd=bare),head)
            self.assertFalse(w.git("status","--porcelain"))
            new = w.git("diff","--name-only","main","results/"+self.rid,cwd=bare)
            self.assertEqual(set(new.splitlines()),{"EXPERIMENTS.csv","PROJECT_STATUS.md",
                             f"results/{self.rid}/comparison.csv",f"results/{self.rid}/receipt.json"})


if __name__ == "__main__":
    unittest.main()
