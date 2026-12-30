"""Publish one validated aggregate run on a separate results branch."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from experiments import workflow as w


def select(rid):
    if not rid:
        files = list(w.QUEUE.glob("*.json"))
        w.require(len(files) == 1, "Use --run-id to select one prepared run. Ready: " +
                  ", ".join(sorted(f.stem for f in files)))
        rid = files[0].stem
    name = w.kind(rid)
    file = w.QUEUE/(rid+".json")
    meta = json.loads(file.read_text())
    folder = w.source(name)/rid
    row, current = w.receipt(folder, name)
    w.require(meta == current, "Prepared files have changed. Publication stopped.")
    return name, file, folder, row, meta


def registry_row(rid, name, r):
    if name == "slot":
        return [rid,name,"opportunities","Residual","PR36=83030b2",r["n"],r["plus"],r["brier_plus"],
                "","","Matched #38 primary scores. Fisher sensitivity only."]
    if name == "residual":
        return [rid,name,"opportunities","Residual","strength=30",r["n"],r["plus"],r["brier_plus"],
                "","","Delta vs Execution %.8f [%s to %s]" % (float(r["delta"]),r["lo"],r["hi"])]
    if name == "partial":
        return [rid,name,"opportunities","Partial","alpha=0.5",r["n"],r["plus"],r["brier_plus"],
                "","","Delta vs CountOnly %.8f [%s to %s]" % (float(r["delta"]),r["lo"],r["hi"])]
    return [rid,name,"matches","RoleAware","half_weight=30","900",r["loss"],r["brier"],
            r["reset"],r["continuous"],"Positive annual settings "+r["positive"]+"/30"]


def files_for(name, source, row, meta):
    rid = source.name
    table = w.load_table(w.ROOT/"EXPERIMENTS.csv", ",".join(w.FIELDS))
    w.require(all(r["run_id"] != rid for r in table), "Run already registered")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(w.FIELDS)
    writer.writerows([r[k] for k in w.FIELDS] for r in table)
    writer.writerow(registry_row(rid, name, row))
    status = (w.ROOT/"PROJECT_STATUS.md").read_text(encoding="utf-8")
    start, end = "<!-- run-start -->", "<!-- run-end -->"
    w.require(status.count(start) == status.count(end) == 1 and status.index(start)<status.index(end),
              "Missing status markers")
    ref = "Execution" if name in ("residual","slot") else "CountOnly"
    detail = (f"Opportunity log loss {float(row['plus']):.6f}, change vs {ref} "
              f"{float(row['delta']):+.6f}. No match or bankroll evaluation." if name != "role"
              else f"RoleAware match log loss {float(row['loss']):.6f}, continuous profit "
                   f"€{float(row['continuous']):.2f}.")
    latest = f"\n[{rid}](results/{rid}/) · {detail} Review with issue #30 before promotion.\n"
    status = status.split(start)[0] + start + latest + end + status.split(end)[1]
    result = {"EXPERIMENTS.csv": buf.getvalue(), "PROJECT_STATUS.md": status}
    for file in w.SCHEMAS[name]:
        raw = (source/file).read_bytes()
        w.require(hashlib.sha256(raw).hexdigest() == meta["tables"][file], "Source changed")
        result[f"results/{rid}/{file}"] = raw.decode("utf-8-sig").replace("\r\n","\n")
    result[f"results/{rid}/receipt.json"] = json.dumps(meta, indent=2, sort_keys=True)+"\n"
    return result


def verify_commit(base, branch, expected):
    w.require(w.git("rev-parse",branch+"^") == base, "Existing branch has a different base")
    changes = w.git("diff","--name-only",base,branch).splitlines()
    w.require(set(changes) == set(expected), "Unexpected changed files")
    for path, content in expected.items():
        committed = subprocess.check_output(["git","show",branch+":"+path],cwd=w.ROOT)
        w.require(committed == content.encode("utf-8"), f"Commit mismatch in {path}")


def create_commit(base, branch, files, rid):
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)/"review"
        w.git("worktree","add","--quiet","--detach",str(tree),base)
        try:
            for path, content in files.items():
                target = tree/path
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(content.encode("utf-8"))
            w.git("add","--",*files,cwd=tree)
            w.git("diff","--cached","--check",cwd=tree)
            w.git("commit","-q","-m",f"Record {rid} aggregate results for #30",cwd=tree)
            verify_commit(base,w.git("rev-parse","HEAD",cwd=tree),files)
            w.git("branch",branch,"HEAD",cwd=tree)
        finally:
            w.git("worktree","remove","--force",str(tree))


def publish(rid=None, dry=False):
    name, file, source, row, meta = select(rid)
    rid = source.name
    branch = "results/"+rid
    base = w.git("rev-parse","HEAD")
    w.require(not w.git("status","--porcelain"), "Commit or set aside local edits first")
    w.require(not (w.ROOT/"results"/rid).exists(), "Destination already exists")
    files = files_for(name,source,row,meta)
    print("Branch",branch,"\nBase",base,"\nFiles",*files,sep="\n")
    print("Summary",registry_row(rid,name,row))
    url = w.git("remote","get-url","--push","--all","origin")
    allowed = {"https://github.com/LinMake/BayesPesisSim","git@github.com:LinMake/BayesPesisSim"}
    w.require(url.removesuffix(".git") in allowed, "Unexpected origin push destination")
    if not dry:
        w.git("fetch","origin","refs/heads/main:refs/remotes/origin/main")
    main = w.git("rev-parse","origin/main")
    if main != base:
        w.require(w.git("for-each-ref","--format=%(objectname)","refs/workflow/bootstrap")==base
                  and w.git("rev-parse","HEAD^")==main,
                  "Start from current origin/main. Sync your checkout before publishing.")
        print("Also includes the local experiment setup commit",base)
        print(w.git("diff","--name-only",main,base))
    if dry:
        print("Preview only. No commit or push.")
        return
    if not w.git("branch","--list",branch):
        create_commit(base,branch,files,rid)
    ref = "refs/heads/"+branch
    verify_commit(base,ref,files)
    commit = w.git("rev-parse",ref)
    w.git("push","origin",commit+":"+ref)
    file.rename(file.with_suffix(".sent"))
    print("Published",commit)
    print("https://github.com/LinMake/BayesPesisSim/compare/main..."+branch+"?expand=1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    try:
        publish(args.run_id,args.dry_run)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
