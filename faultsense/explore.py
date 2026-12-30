"""Make descriptive plots on the training fold only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import DATA, LEVELS, RATES, load, subset
from .features import aligned


def explore():
    x, y, f = load()
    train = f["train"]
    z = aligned(subset(x, train))
    means = z.mean(2)
    flag = np.load(DATA / "profile.npy")[train, 4]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    names = list(RATES)
    ax = axes[0, 0]
    im = ax.imshow(np.corrcoef(means.T), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set(
        xticks=range(17),
        xticklabels=names,
        yticks=range(17),
        yticklabels=names,
        title="Cycle mean correlations",
    )
    ax.tick_params(axis="x", rotation=90)
    fig.colorbar(im, ax=ax)
    ax = axes[0, 1]
    ax.boxplot(
        (means - means.mean(0)) / means.std(0), tick_labels=names, showfliers=False
    )
    ax.tick_params(axis="x", rotation=90)
    ax.set_title("Cycle averages in training standard deviations")
    ax = axes[1, 0]
    labels = [f"{s} {level}" for s, v in LEVELS.items() for level in v]
    base = None
    for stable in [0, 1]:
        counts = [
            ((y[train, i] == j) & (flag == stable)).sum()
            for i, v in enumerate(LEVELS.values())
            for j in range(len(v))
        ]
        ax.barh(
            labels,
            counts,
            left=base if stable else None,
            label=["stable", "transition"][stable],
        )
        base = counts
    ax.legend()
    ax.set_xlabel("Training cycles")
    ax = axes[1, 1]
    for j, level in enumerate(LEVELS["valve"]):
        ax.plot(z[y[train, 1] == j, 1].mean(0), label=f"{level}%")
    ax.set(title="PS2 by valve setting", xlabel="Second", ylabel="Mean pressure (bar)")
    ax.legend()
    fig.savefig("docs/training.png", dpi=125)


if __name__ == "__main__":
    explore()
