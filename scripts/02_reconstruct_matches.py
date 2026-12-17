# %% 02 reconstruct matches
if __name__ == "__main__":
    from bayespesissim.reconstruction import replay, verify

    replay.main()
    verify.verify()
