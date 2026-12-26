"""Freeze the lineage of each comparison before scoring or combining ledgers."""
import json
from pathlib import Path

from .common import digest


def manifest(folder):
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def verified(folder, meta, name):
    path = folder / name
    if not path.is_file() or digest(path) != meta["outputs"].get(name):
        raise ValueError(f"Missing or changed {folder.name}/{name}")
    return path


def dependencies(meta, filename):
    # A private archive may have moved between Windows and POSIX machines.
    for raw, fingerprint in meta["inputs"].items():
        path = Path(raw.replace(chr(92), "/"))
        if path.name == filename:
            yield path.parent.name, fingerprint


def parent(root, child, prefix, model):
    """Follow all four annual inputs back to a single completed parent."""
    names = [f"{year}_{model}.csv" for year in range(2023, 2027)]
    sources = []
    for name in names:
        matches = [(p, h) for p, h in dependencies(child, name) if p.startswith(prefix + "_")]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous parent for {name}")
        sources.append(matches[0])
    if len({p for p, _ in sources}) != 1:
        raise ValueError("Mixed parent snapshots across seasons")
    folder = root / sources[0][0]
    meta = manifest(folder)
    for name, (_, expected) in zip(names, sources):
        if meta["outputs"].get(name) != expected:
            raise ValueError(f"Parent hash mismatch for {name}")
        verified(folder, meta, name)
    return folder


def check_ledger(meta, config, odds_hash):
    prices = [h for _, h in dependencies(meta, "odds.csv")]
    if prices != [odds_hash]:
        raise ValueError("Archived odds differ from comparison prices")
    saved = meta["config"]
    if (
        saved["betting"] != config["betting"]
        or saved["research"]["priced_years"] != config["research"]["priced_years"]
    ):
        raise ValueError("Archived staking settings or priced years differ")


def freeze_stream(out, folder, stream, runners, odds_hash):
    root = folder.parent
    meta = manifest(folder)
    context = parent(root, meta, f"FinishStudy{stream}", "FinishContext")
    folders = [context]
    if runners:
        bat = parent(root, meta, f"BatterStudy{stream}", "FinishBatter")
        if parent(root, manifest(bat), f"FinishStudy{stream}", "FinishContext") != context:
            raise ValueError("Batter and runner studies used different context snapshots")
        folders.append(bat)
    folders.append(folder)
    cfg = out.config["research"]
    pins = cfg.setdefault("snapshots", {})
    paths = []
    for source in folders:
        path = out.source(source / "manifest.json")
        saved = manifest(source)
        settings = saved["config"]["research"]
        if (
            settings["trials"] != 10000
            or settings["simulation_seed"] != 42
            or settings["match_offset"] != stream * 40000000
            or settings["evaluation_years"] != cfg["evaluation_years"]
        ):
            raise ValueError(f"Simulation configuration mismatch in {source.name}")
        pins[source.name] = {"stream": stream, "manifest_sha256": out.inputs[str(path)]}
        for name in ("forecasts.csv", "simulated.csv"):
            out.source(verified(source, saved, name))
        paths.append(source)
    if odds_hash is not None:
        check_ledger(meta, out.config, odds_hash)
        out.source(verified(folder, meta, "bankroll.csv"))
    return paths
