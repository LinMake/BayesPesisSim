"""Run the current experiment or collect an existing completed run."""
import argparse
import subprocess
from experiments import workflow as w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", metavar="RUN_ID", help="Validate existing output without rerunning")
    mode.add_argument("--check", action="store_true", help="Check the local adapter only")
    parser.add_argument("--experiment", choices=w.PREFIX)
    args = parser.parse_args()
    if args.collect:
        if args.experiment and w.kind(args.collect) != args.experiment:
            parser.error("Experiment and run ID differ")
        w.prepare(args.collect)
        return
    name = args.experiment or (w.ROOT/"experiments/current.txt").read_text().strip()
    w.require(name in w.PREFIX, "Unknown current experiment")
    if not args.check and any(w.QUEUE.glob(w.PREFIX[name]+"_*.json")):
        parser.error("A completed run is ready. Review it with publish.py --dry-run before rerunning.")
    w.launch(name, args.check)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
