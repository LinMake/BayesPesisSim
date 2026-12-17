"""Draw the quarter Kelly comparison for one configurable edge and stake cap."""
import matplotlib.pyplot as plt


def plot(paths, path, edge=0.15, cap=0.05, fraction=0.25):
    subset = paths[(paths.edge == edge) & (paths.cap == cap) & (paths.fraction == fraction)]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    for support, group in subset.groupby("support"):
        ax.step(
            range(len(group)),
            group.balance,
            where="post",
            label=f"{support:.0%} support" if support else "Unfiltered",
        )
    ax.set(
        title=f"Bankroll • {fraction:.0%} Kelly • {edge:.0%} edge • {cap:.0%} cap",
        xlabel="Match day index",
        ylabel="Balance (€)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
