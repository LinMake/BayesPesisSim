"""Local experiment adapters. Only reviewed aggregate table schemas can be exported."""
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LAB = Path(os.environ.get("PESIS_LAB", ROOT.parent / "Pesapallo/issue30/outputs")).resolve()
QUEUE = ROOT / "outputs" / "ready"
PREFIX = {"partial": "Partial", "role": "RoleShrinkComparison"}
SUMMARY = "model,loss,brier,bets,2025,2026,reset,continuous,drawdown,no_top5,positive,median"
SENSITIVITY = "model,edge,year,bets,profit"
COMPARISON = "metric,year,n,games,base,plus,delta,lo,hi,brier_base,brier_plus,reference,alpha"
SCHEMAS = {
    "partial": {"comparison.csv": COMPARISON},
    "role": {"role_summary.csv": SUMMARY, "role_sensitivity.csv": SENSITIVITY},
}
ENGINE = "01120c8b4a556c6eda0ee46be729ff4ac6daa3f2"
FIELDS = "run_id,experiment,stage,model,parameter,n,log_loss,brier,reset_eur,continuous_eur,result".split(",")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd or ROOT, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kind(rid):
    for name, prefix in PREFIX.items():
        if re.fullmatch(prefix + r"_[0-9]{8}T[0-9]{6,12}Z", rid):
            return name
    raise ValueError("Invalid run ID")


def source(name):
    return LAB / "partial_pool" if name == "partial" else ROOT / "outputs"


def runner(name):
    return LAB / "partial_pool/compare.py" if name == "partial" else ROOT / "outputs/role.py"


def load_table(path, header):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked table {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream, strict=True)
        require(table.fieldnames == header.split(","), f"Unexpected columns in {path.name}")
        rows = list(table)
    require(all(None not in row and None not in row.values() for row in rows), "Bad CSV width")
    return rows


def numbers(row, exclude=()):
    for key, value in row.items():
        if key not in exclude:
            require(re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", value, re.ASCII)
                    and math.isfinite(float(value)), f"Invalid number in {key}")


def validate_partial(rows):
    sizes = {"all": 93636, "2023": 22717, "2024": 23934, "2025": 23617, "2026": 23368,
             "role_new": 12879, "role_few": 31346, "role_established": 41642}
    refs = ("Execution", "CountOnly", "RoleAware")
    expected = set(itertools.product(sizes, refs))
    seen = {}
    for r in rows:
        numbers(r, ("metric", "year", "reference"))
        key = (r["year"], r["reference"])
        require(key in expected, "Unexpected or repeated comparison")
        expected.remove(key)
        require(r["metric"] == "Partial" and float(r["alpha"]) == .5, "Wrong pilot")
        require(int(r["n"]) == sizes[key[0]] and 0 < int(r["games"]) <= 898, "Wrong sample")
        require(float(r["lo"]) <= float(r["hi"]) and
                math.isclose(float(r["plus"])-float(r["base"]), float(r["delta"]), abs_tol=1e-10),
                "Inconsistent log loss comparison")
        for field in ("base", "plus", "brier_base", "brier_plus"):
            require(0 <= float(r[field]) <= (1 if "brier" in field else 100), "Invalid score")
        values = (r["games"], r["plus"], r["brier_plus"])
        require(seen.setdefault(key[0], values) == values, "Candidate varies across references")
    require(not expected, "Incomplete comparisons")
    return next(r for r in rows if r["year"] == "all" and r["reference"] == "CountOnly")


def validate_role(summary, sensitivity):
    models = {"TrackRun2", "FinishRunner", "CountOnly", "RoleAware"}
    expected = set(itertools.product(models | {"Execution"},
                   (.08, .09, .095, .10, .105, .11, .12), ("all", "2025", "2026")))
    primary = {}
    for r in sensitivity:
        numbers(r, ("model", "year"))
        key = (r["model"], float(r["edge"]), r["year"])
        require(key in expected and 0 <= int(r["bets"]) <= 442, "Unexpected ledger cell")
        expected.remove(key)
        if key[1] == .10:
            primary[key[0], key[2]] = r
    require(not expected, "Missing ledger cells")
    for r in summary:
        numbers(r, ("model",))
        m = r["model"]
        require(m in models, "Unexpected or repeated model")
        models.remove(m)
        require(0 <= float(r["brier"]) <= 1 and 0 <= float(r["drawdown"]) <= 1
                and float(r["loss"]) >= 0 and 0 <= int(r["positive"]) <= 30, "Invalid metric")
        require(int(r["bets"]) == int(primary[m,"all"]["bets"]), "Bet count mismatch")
        for year in ("2025","2026","all"):
            value = r["continuous" if year == "all" else year]
            require(math.isclose(float(value), float(primary[m,year]["profit"]), abs_tol=1e-8),
                    "Profit mismatch")
        require(math.isclose(float(r["reset"]), float(r["2025"])+float(r["2026"]), abs_tol=1e-8),
                "Annual sum mismatch")
    require(not models, "Incomplete summary")
    return next(r for r in summary if r["model"] == "RoleAware")


def validate(folder, name):
    tables = [load_table(folder/file, header) for file, header in SCHEMAS[name].items()]
    return validate_partial(*tables) if name == "partial" else validate_role(*tables)


def provenance(name, folder):
    if name == "partial":
        names = {"pooling.py","compare.py","execution26_conditional.py","context.py",
                 "split_effects.csv","role_counts.csv","role_events.csv"}
        rows = load_table(folder/"inputs.csv", "file,sha256")
        require(len(rows) == len(names) and {r["file"] for r in rows} == names, "Input list changed")
        for r in rows:
            root = LAB / ("partial_pool" if r["file"] in ("pooling.py","compare.py") else "player_context")
            require(sha(root/r["file"]) == r["sha256"], f"Changed input {r['file']}")
        return sha(folder/"inputs.csv")
    manifest = LAB/"research"/folder.name/"manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    require(data["commit"] == ENGINE and
            data["config"]["research"]["experiment"] == "RoleShrinkComparison", "Wrong role engine")
    return sha(manifest)


def receipt(folder, name):
    row = validate(folder, name)
    inputs = provenance(name, folder)
    return row, {"run_id": folder.name, "inputs_sha256": inputs,
                 "tables": {file: sha(folder/file) for file in SCHEMAS[name]}}


def prepare(rid):
    name = kind(rid)
    row, meta = receipt(source(name)/rid, name)
    QUEUE.mkdir(parents=True, exist_ok=True)
    file = QUEUE/(rid+".json")
    if file.exists():
        require(json.loads(file.read_text()) == meta, "Run changed after validation")
    else:
        with file.open("x") as stream:
            json.dump(meta, stream, indent=2)
    print(f"Validated {rid}", row)
    print("Review the aggregate tables in", source(name)/rid)
    print("Preview with python publish.py --dry-run")


def invoke(name, action):
    script = runner(name)
    require(script.is_file(), f"Missing private adapter {script}. See docs/workflow.md")
    env = os.environ.copy()
    conda = Path.home()/"anaconda3/envs/bayespesis"
    py = os.environ.get("PESIS_PYTHON") or (conda/"python.exe" if (conda/"python.exe").is_file()
                                          else Path(sys.executable))
    prefix = Path(py).parent
    if os.name == "nt":
        env["PATH"] = os.pathsep.join(map(str, [prefix, prefix/"Library/bin", prefix/"Scripts", env["PATH"]]))
        env["CONDA_PREFIX"] = str(prefix)
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([str(py), "-B", "-u", str(script), action], cwd=script.parent, env=env, check=True)


def launch(name, check=False):
    if check:
        invoke(name, "check")
        return
    folder = source(name)
    pattern = PREFIX[name] + "_*"
    before = set(folder.glob(pattern))
    invoke(name, "run")
    created = [p for p in set(folder.glob(pattern))-before if p.is_dir()]
    require(len(created) == 1, "Expected exactly one new result. Use --collect with the exact ID.")
    prepare(created[0].name)
