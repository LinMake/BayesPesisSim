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
SLOT_ID = "Residual_20261230T194314108220Z"
SLOT_PANEL = ROOT/"outputs"/"residual"/SLOT_ID/"slot_input_private.csv"
SLOT_ARCHIVE = ROOT/"results"/SLOT_ID/"comparison.csv"
SLOT_REFS = {"execution":"Execution", "blind":"Blind", "count_only":"CountOnly", "role_aware":"RoleAware"}
PREFIX = {"slot":"SlotCheck", "residual": "Residual", "partial": "Partial", "role": "RoleShrinkComparison"}
SUMMARY = "model,loss,brier,bets,2025,2026,reset,continuous,drawdown,no_top5,positive,median"
SENSITIVITY = "model,edge,year,bets,profit"
COMPARISON = "metric,year,n,games,base,plus,delta,lo,hi,brier_base,brier_plus,reference,alpha"
SCHEMAS = {
    "slot": {"comparison.csv": "method,year,n,games,base,plus,delta,lo,hi,brier_base,brier_plus,reference"},
    "residual": {"comparison.csv": COMPARISON.removesuffix("alpha")+"strength,adjusted"},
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
    if name == "slot":
        return ROOT/"outputs"/"slot"
    if name == "residual":
        return ROOT / "outputs" / "residual"
    return LAB / "partial_pool" if name == "partial" else ROOT / "outputs"


def runner(name):
    if name == "slot":
        return ROOT/"experiments/slot_check.py"
    if name == "residual":
        return ROOT / "experiments/residual.py"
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


def validate_partial(rows, residual=False):
    sizes = {"all": 93636, "2023": 22717, "2024": 23934, "2025": 23617, "2026": 23368,
             "role_new": 12879, "role_few": 31346, "role_established": 41642}
    refs = ("Execution", "CountOnly", "RoleAware")
    if residual:
        refs += ("Blind",)
    expected = set(itertools.product(sizes, refs))
    seen = {}
    for r in rows:
        numbers(r, ("metric", "year", "reference"))
        key = (r["year"], r["reference"])
        require(key in expected, "Unexpected or repeated comparison")
        expected.remove(key)
        if residual:
            require(r["metric"] == "Residual" and int(r["strength"]) == 30, "Wrong study")
            require(0 <= int(r["adjusted"]) <= int(r["n"]), "Invalid coverage")
            if key[0] == "role_new":
                require(int(r["adjusted"]) == 0, "New role lost baseline")
                if key[1] == "Execution":
                    require(float(r["delta"]) == 0 and r["base"] == r["plus"]
                            and r["brier_base"] == r["brier_plus"], "Unseen slot changed")
            if key[0] == "all":
                require(int(r["adjusted"]) > 0, "No supported role contrasts")
        else:
            require(r["metric"] == "Partial" and float(r["alpha"]) == .5, "Wrong pilot")
        require(int(r["n"]) == sizes[key[0]] and 0 < int(r["games"]) <= 898, "Wrong sample")
        require(float(r["lo"]) <= float(r["hi"]) and
                math.isclose(float(r["plus"])-float(r["base"]), float(r["delta"]), abs_tol=1e-10),
                "Inconsistent log loss comparison")
        for field in ("base", "plus", "brier_base", "brier_plus"):
            require(0 <= float(r[field]) <= (1 if "brier" in field else 100), "Invalid score")
        values = (r["games"], r["plus"], r["brier_plus"], r.get("adjusted"))
        require(seen.setdefault(key[0], values) == values, "Candidate varies across references")
    require(not expected, "Incomplete comparisons")
    if residual:
        require(sum(int(seen[str(y)][3]) for y in range(2023,2027)) == int(seen["all"][3]),
                "Coverage differs across folds")
        require(int(seen["role_few"][3]) + int(seen["role_established"][3])
                == int(seen["all"][3]), "Coverage differs across support groups")
    primary = "Execution" if residual else "CountOnly"
    return next(r for r in rows if r["year"] == "all" and r["reference"] == primary)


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


def slot_module():
    for root in (LAB/"verify36-code", ROOT):
        path = root/"src/pesisresearch/slot_reference.py"
        if path.is_file() and sha(path) == "f91a4910006b26937375f9e884cd1b36eee1d9b3eb3ac6786fdb807a9b2eab32":
            return path
    raise ValueError("Missing or modified #36 reference. See docs/workflow.md")


def slot_inputs():
    files = [slot_module(), SLOT_PANEL, runner("slot"), runner("residual"), SLOT_ARCHIVE]
    hashes = {path.name:sha(path) for path in files}
    require(hashes[SLOT_PANEL.name] == "b68f4a01559cfb36d4a82e7a2bd9f431ec84be957c9891480c1522bfb07f8c90",
            "Expected the original #38 panel")
    return hashes


def validate_slot(rows):
    archived = load_table(SLOT_ARCHIVE, SCHEMAS["residual"]["comparison.csv"])
    old = {(r["year"],r["reference"]):r for r in archived}
    expected = set(itertools.product(("residual","fisher"), ("all","2023","2024","2025","2026"), SLOT_REFS))
    candidates = {}
    for r in rows:
        key = method, year, ref = r["method"], r["year"], r["reference"]
        require(key in expected, "Unexpected or duplicate slot comparison")
        expected.remove(key)
        numbers(r, ("method","year","reference"))
        baseline = old[year,SLOT_REFS[ref]]
        require(all(r[k] == baseline[k] for k in ("n","games")), "Wrong slot sample")
        fields = ["base","brier_base"]
        if method == "residual":
            fields.extend(["plus","brier_plus","delta"])
        require(all(abs(float(r[k])-float(baseline[k])) <= 1e-12 for k in fields),
                "Point estimates differ from #38")
        loss, brier = float(r["plus"]), float(r["brier_plus"])
        delta = float(r["delta"])
        require(loss >= 0 and 0 <= brier <= 1 and float(r["lo"]) <= delta <= float(r["hi"])
                and abs(loss-float(r["base"])-delta) <= 1e-12, "Invalid slot scores")
        require(candidates.setdefault((method,year),(loss,brier)) == (loss,brier),
                "Candidate changed between references")
        if key == ("residual","all","execution"):
            primary = r
    require(not expected, "Incomplete slot comparison")
    return primary


def validate(folder, name):
    tables = [load_table(folder/file, header) for file, header in SCHEMAS[name].items()]
    if name == "role":
        return validate_role(*tables)
    if name == "slot":
        return validate_slot(*tables)
    return validate_partial(*tables, residual=name == "residual")


def residual_inputs():
    from itertools import chain
    files = [runner("residual"), LAB/"player_context/context.py",
             LAB/"player_context/split_effects.csv", LAB/"player_context/role_events.csv",
             LAB/"match_sim/value/states.parquet", LAB/"integrity/events.parquet"]
    plays = sorted((LAB/"reconstruction/plays").glob("202[1-6]*parquet"))
    require({p.name[:4] for p in plays} == set(map(str,range(2021,2027))), "Missing replay years")
    hashes = {p.name:sha(p) for p in chain(files,plays)}
    require(hashes["split_effects.csv"]=="f6c6036170b7775853040707f44dabb20b1bacd7baebfc7582a8e3f57f850fd8"
            and hashes["role_events.csv"]=="8bc18e59888ef0f4e06301dd6e115a6c303d59a86d28b6fdfc613429d8f59a5f",
            "Frozen execution inputs differ from the partial pilot")
    require(hashes["context.py"]=="8f6ba3dc2cbb3a1308faa8ad4f6384cca70e82bbcbac5879612e2839cd153470",
            "Review changed private context loader before running")
    return hashes


def provenance(name, folder):
    if name == "slot":
        manifest = folder/"inputs.json"
        require(json.loads(manifest.read_text(encoding="utf-8")) == slot_inputs(), "Slot inputs changed")
        return sha(manifest)
    if name == "residual":
        rows = load_table(folder/"inputs.csv", "file,sha256")
        hashes = residual_inputs()
        require(len(rows) == len(hashes) and {r["file"]:r["sha256"] for r in rows} == hashes,
                "Residual inputs changed")
        return sha(folder/"inputs.csv")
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
