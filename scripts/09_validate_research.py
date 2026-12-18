# %% 09_validate_research
if __name__ == "__main__":
    import sys
    from bayespesissim.config import ROOT

    # Works with the existing editable install, including VS Code interactive cells.
    sys.path.insert(0, str(ROOT / "src"))
    from pesisresearch.validation import main

    main()
