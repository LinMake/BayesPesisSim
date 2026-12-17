# %% 05 validate model
if __name__ == "__main__":
    from bayespesissim.evaluation.rolling import metrics
    from bayespesissim.config import MODEL, ROOT
    import pandas as pd

    frame = pd.read_csv(MODEL / "predictions.csv").set_index("game_id")
    benchmark = ROOT / "data/benchmark.csv"
    if benchmark.exists():
        frame["external"] = (
            pd.read_csv(benchmark).set_index("game_id", verify_integrity=True).probability
        )
    scores = metrics(frame)
    scores.to_csv(MODEL / "scores.csv", index=False)
    print(scores.to_string(index=False))
