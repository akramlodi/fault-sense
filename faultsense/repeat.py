"""Estimate seed sensitivity using validation data only, without changing deployed files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import train
from .data import OUT, load, subset
from .features import aligned, features


def main():
    c = train.config()
    torch.set_num_threads(c["threads"])
    x, y, f = load()
    a, b = f["train"], f["val"]
    results = {}
    for deep, names in [(False, ["forest", "xgb"]), (True, ["cnn", "gru"])]:
        transform = aligned if deep else features
        tr = transform(subset(x, a))
        val = transform(subset(x, b))
        for name in names:
            original = json.loads((OUT / f"{name}.json").read_text())
            scores = {str(c["seed"]): max(original["history"])}
            for i in range(1, c["repeats"]):
                seed = c["seed"] + i
                params = {**c, "seed": seed}
                if deep:
                    with TemporaryDirectory() as tmp:
                        model, hist = train.temporal(
                            name,
                            tr,
                            y[a],
                            val,
                            y[b],
                            params,
                            original["device"],
                            Path(tmp),
                        )
                        result = max(hist)
                else:
                    model = train.classical(
                        name, tr, y[a], params, original["selected"]
                    )
                    result = train.score(y[b], model.predict(val))
                scores[str(seed)] = result
            results[name] = scores
            print(name, scores, flush=True)
    (OUT / "seeds.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
