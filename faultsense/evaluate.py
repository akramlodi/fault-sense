"""Run after freezing all checkpoints. No selection or fitting here."""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from .data import DATA, LEVELS, load, subset
from .models import restore
from .train import config, score


def metrics(a, b, levels):
    ids = np.arange(len(levels))
    report = classification_report(
        a,
        b,
        labels=ids,
        target_names=list(map(str, levels)),
        output_dict=True,
        zero_division=0,
    )
    report["false_alarm"] = float(np.mean(b[a == 0] != 0))
    report["matrix"] = confusion_matrix(a, b, labels=ids).tolist()
    return report


def block_spread(y, p, seed):
    """Bootstrap complete test settings. Keep absent-class F1 fixed at zero."""
    _, g = np.unique(y, axis=0, return_inverse=True)
    n = int(g.max() + 1)
    draws = np.random.default_rng(seed).integers(n, size=(1000, n))
    scores = []
    for a, b, levels in zip(y.T, p.T, LEVELS.values()):
        k = len(levels)
        counts = np.zeros((n, k, k))
        np.add.at(counts, (g, a, b), 1)
        cm = counts[draws].sum(1)
        scores.append(
            (2 * cm.diagonal(axis1=1, axis2=2) / (cm.sum(1) + cm.sum(2)).clip(1)).mean(
                1
            )
        )
    return np.percentile(np.mean(scores, axis=0), [2.5, 97.5]).tolist()


def main():
    c = config()
    torch.set_num_threads(c["threads"])
    raw, y, f = load()
    idx = f["test"]
    flag = np.load(DATA / "profile.npy")[idx, 4]
    x = subset(raw, idx)
    y = y[idx]
    reports = {}
    fig, axes = plt.subplots(
        len(c["models"]), 4, figsize=(11, 13), layout="constrained", squeeze=False
    )
    for row, name in enumerate(c["models"]):
        m = restore(name)
        pred = m.predict(m.transform(x))
        elapsed = []
        for i in range(55):
            sample = subset(x, [i % len(idx)])
            start = time.perf_counter()
            single = m.predict(m.transform(sample))
            elapsed.append((time.perf_counter() - start) * 1000)
            np.testing.assert_array_equal(single[0], pred[i % len(idx)])
        r = dict(
            macro=score(y, pred),
            spread=block_spread(y, pred, c["seed"]),
            ms=np.percentile(elapsed[5:], [50, 95]).tolist(),
            errors_by_flag={
                str(j): [
                    int(np.any(pred[flag == j] != y[flag == j], axis=1).sum()),
                    int((flag == j).sum()),
                ]
                for j in [0, 1]
            },
        )
        for col, (component, levels) in enumerate(LEVELS.items()):
            d = metrics(y[:, col], pred[:, col], levels)
            r[component] = d
            ax = axes[row, col]
            cm = np.array(d["matrix"])
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            ticks = range(len(levels))
            ax.set(xticks=ticks, yticks=ticks, xticklabels=levels, yticklabels=levels)
            if row == 0:
                ax.set_title(component)
            if col == 0:
                ax.set_ylabel(name + " · actual")
            if row == len(c["models"]) - 1:
                ax.set_xlabel("Predicted")
            for (i, j), val in np.ndenumerate(cm):
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > cm[i].sum() / 2 else "black",
                )
        reports[name] = r
        print(name, r["macro"], r["ms"])
    fig.savefig("docs/confusion.png", dpi=130)
    Path("docs/metrics.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
