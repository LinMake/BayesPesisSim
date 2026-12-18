# %% Extract older appearance tables without changing the model archive.
if __name__ == "__main__":
    import sys
    from bayespesissim.config import ROOT, OUTPUT

    sys.path.insert(0, str(ROOT / "src"))
    from pesisresearch.archive import build, completed

    build(completed(OUTPUT / "research", "history"))
