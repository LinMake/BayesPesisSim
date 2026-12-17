# %% 07 predict match
if __name__ == "__main__":
    from bayespesissim.evaluation.rolling import predict
    import sys

    # Choose a recorded match with a known starting lineup.
    game_id = int(sys.argv[1]) if len(sys.argv) == 2 and sys.argv[1].isdigit() else 128925
    print(predict(game_id=game_id).drop(columns="result"))
