# %% 03 train model
if __name__ == "__main__":
    from bayespesissim.data import appearances, features
    from bayespesissim.simulation import transitions
    from bayespesissim.bayesian.posterior import train

    appearances.run()
    features.build()
    transitions.prepare()
    print(train().tail())
