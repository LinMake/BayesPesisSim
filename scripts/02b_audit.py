# %% 02b audit
if __name__ == "__main__":
    from bayespesissim.audit import events, compare, nested, summary
    from bayespesissim.config import data_root

    events.build()
    compare.run(data_root())
    nested.run()
    summary.run()
