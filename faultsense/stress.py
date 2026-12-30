"""Validation-only challenges on identical cycles across families."""

import json

import numpy as np
import torch
import xgboost as xgb

from .data import LEVELS, OUT, RATES, load, subset
from .features import STATS, features
from .models import restore
from .train import classical, config, score


def perturb(raw, stats, mode, rng, c):
    result = {}
    for s, x in raw.items():
        mu, sd = stats[s]
        if mode == "noise":
            x = x + rng.normal(0, c["noise"] * sd, x.shape).astype("f")
        elif mode == "missing":
            mask = rng.random(x.shape) < c["missing"]
            x = x.copy()
            for row, bad in zip(x, mask):
                if bad.all():
                    row[:] = mu
                else:
                    row[bad] = np.interp(
                        np.flatnonzero(bad), np.flatnonzero(~bad), row[~bad]
                    )
        elif (mode == "no_PS2" and s == "PS2") or (
            mode == "physical" and s in ("CE", "CP", "SE")
        ):
            x = np.full_like(x, mu)
        result[s] = x
    return result


def explain(model, x):
    result = {}
    matrix = xgb.DMatrix(x)
    for name, head in zip(LEVELS, model.model):
        values = head.get_booster().predict(
            matrix, pred_contribs=True, strict_shape=True
        )
        weights = abs(values[:, :, :-1]).mean((0, 1))
        sensors = weights.reshape(len(RATES), -1).sum(1)
        names = [f"{s}.{stat}" for s in RATES for stat in STATS]

        def top(keys, w):
            return {keys[i]: round(float(w[i]), 4) for i in w.argsort()[::-1][:5]}

        result[name] = dict(
            sensors=top(list(RATES), sensors), features=top(names, weights)
        )
    return result


def main():
    c = config()
    torch.set_num_threads(c["threads"])
    raw, y, f = load()
    val = subset(raw, f["val"])
    target = y[f["val"]]
    stats = {}
    for s, x in raw.items():
        train = x[f["train"]]
        stats[s] = (float(train.mean(dtype=float)), float(train.std(dtype=float)))
    models = {n: restore(n) for n in c["models"] if n != "dummy"}
    rng = np.random.default_rng(c["seed"])
    results = {}
    for mode in (
        "clean",
        "noise",
        "missing",
        "no_PS2",
        "physical",
        "first30",
        "first15",
    ):
        rows = {name: [] for name in models}
        for _ in range(c["repeats"] if mode in ("missing", "noise") else 1):
            changed = perturb(val, stats, mode, rng, c)
            seconds = int(mode[5:]) if mode.startswith("first") else 60
            x = features(changed, seconds)
            if mode == "clean":
                (OUT / "shap.json").write_text(
                    json.dumps(explain(models["xgb"], x), indent=2)
                )
                full = x
            for name, bundle in models.items():
                inputs = (
                    x
                    if bundle.mean is None
                    else bundle.transform(changed)[:, :, :seconds]
                )
                rows[name].append(score(target, bundle.predict(inputs)))
        print(mode, rows, flush=True)
        results[mode] = rows
    # Refit feature ablations with the chosen depths fixed.
    train = features(subset(raw, f["train"]))
    for label, mask in {
        "basic": np.arange(train.shape[1]) % len(STATS) < 4,
        "physical_refit": np.arange(train.shape[1]) < 14 * len(STATS),
    }.items():
        results[label] = {}
        for name in ("forest", "xgb"):
            depth = json.loads((OUT / f"{name}.json").read_text())["selected"]
            m = classical(name, train[:, mask], y[f["train"]], c, depth)
            results[label][name] = [score(target, m.predict(full[:, mask]))]
    (OUT / "stress.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
