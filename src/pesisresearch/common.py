"""Create independent research snapshots. A failed run never replaces an earlier one."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd
from bayespesissim.config import ROOT, OUTPUT, settings


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Snapshot:
    def __init__(self, label):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.folder = OUTPUT / "research" / f"{label}_{stamp}"
        self.folder.mkdir(parents=True)
        self.inputs = {}
        self.config = {k: settings(k) for k in ("research", "simulation", "model", "betting")}
        print("Research output", self.folder, flush=True)

    def source(self, path):
        if path.is_file():
            self.inputs[str(path)] = digest(path)
        return path

    def write(self, name, frame):
        pd.DataFrame(frame).to_csv(self.folder / (name + ".csv"), index=False)

    def finish(self, report):
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = "unknown"
        meta = dict(
            commit=revision,
            python=sys.version,
            platform=platform.platform(),
            numpy=np.__version__,
            pandas=pd.__version__,
            config=self.config,
            inputs=self.inputs,
            code={
                str(p.relative_to(ROOT)): digest(p)
                for sub in ("src", "scripts")
                for p in (ROOT / sub).rglob("*.py")
            },
        )
        (self.folder / "report.md").write_text(report, encoding="utf8")
        meta["outputs"] = {p.name: digest(p) for p in self.folder.iterdir() if p.is_file()}
        (self.folder / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        print(report)
