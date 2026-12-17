# %% 04 simulate matches
if __name__ == "__main__":
    from bayespesissim.evaluation.rolling import predict
    from bayespesissim.config import MODEL

    predictions = predict()
    predictions.to_csv(MODEL / "predictions.csv")
    print(predictions.head())
