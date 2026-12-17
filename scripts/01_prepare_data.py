# %% 01 prepare data
if __name__ == "__main__":
    from bayespesissim.data.loading import main as extract
    from bayespesissim.config import data_root

    extract(data_root())
