# %% Historical horizon screen. Run after 08, 09 and 10.
if __name__ == "__main__":
    import sys
    from bayespesissim.config import ROOT

    sys.path.insert(0, str(ROOT / "src"))
    from pesisresearch.horizon import BRANCHES, YEARS, run

    run(BRANCHES, 1000, 42, YEARS[1:])
