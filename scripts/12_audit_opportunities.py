# %% Verify the runner and point tags. Requires 02b and 10.
if __name__ == "__main__":
    import sys
    from bayespesissim.config import ROOT

    sys.path.insert(0, str(ROOT / "src"))
    from pesisresearch import opportunity, tag_history

    opportunity.main()
    tag_history.main()
