# %% Evaluate nested models for the first-only state. Run after 12.
if __name__ == "__main__":
    import sys
    from bayespesissim.config import ROOT

    sys.path.insert(0, str(ROOT / "src"))
    from pesisresearch.event_study import run

    run(["H00", "E00", "E01", "E03", "E04", "E05"], 1000, 42)
