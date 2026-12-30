"""Run each candidate family in its own process for meaningful RSS peaks."""

import json
import resource
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from xgboost import XGBClassifier

from .data import OUT, load, subset
from .features import aligned, features
from .models import WIDTHS, Bundle, Temporal, restore


def config():
    return tomllib.loads(Path("config.toml").read_text())


def score(y, p):
    return float(
        np.mean(
            [f1_score(a, b, average="macro", zero_division=0) for a, b in zip(y.T, p.T)]
        )
    )


def classical(name, x, y, c, depth):
    heads = []
    for col in y.T:
        args = dict(
            n_estimators=c["trees"],
            max_depth=depth,
            random_state=c["seed"],
            n_jobs=c["threads"],
        )
        if name == "dummy":
            model = DummyClassifier(strategy="prior").fit(x, col)
        elif name == "forest":
            model = RandomForestClassifier(**args, class_weight="balanced").fit(x, col)
        elif name == "xgb":
            model = XGBClassifier(**args, tree_method="hist", learning_rate=0.1).fit(
                x, col, sample_weight=compute_sample_weight("balanced", col)
            )
        else:
            raise ValueError(name)
        heads.append(model)
    return Bundle(name, heads)


def temporal(name, x, y, v, target, c, device, directory=None):
    directory = directory or OUT
    torch.manual_seed(c["seed"])
    mean = x.mean((0, 2), keepdims=True)
    scale = x.std((0, 2), keepdims=True).clip(1e-6)
    train = torch.from_numpy((x - mean) / scale)
    val = torch.from_numpy((v - mean) / scale).to(device)
    labels = torch.from_numpy(y)
    net = Temporal(name, c["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"])
    losses = [
        nn.CrossEntropyLoss(
            weight=torch.tensor(
                1 / np.bincount(col), dtype=torch.float32, device=device
            )
        )
        for col in y.T
    ]
    history = []
    for epoch in range(c["epochs"]):
        net.train()
        for idx in torch.randperm(len(x)).split(c["batch"]):
            opt.zero_grad()
            logits = net(train[idx].to(device)).split(WIDTHS, 1)
            loss = sum(
                fn(out, t.to(device))
                for fn, out, t in zip(losses, logits, labels[idx].T)
            )
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = np.column_stack(
                [a.argmax(1).cpu().numpy() for a in net(val).split(WIDTHS, 1)]
            )
        history.append(score(target, pred))
        if np.argmax(history) == epoch:
            torch.save(net.state_dict(), directory / f"{name}.pt")
        elif epoch - np.argmax(history) >= c["patience"]:
            break
    net.cpu().load_state_dict(
        torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
    )
    return Bundle(name, net, mean, scale), history


def fit(name, c):
    torch.set_num_threads(c["threads"])
    raw, y, f = load()
    a, b = f["train"], f["val"]
    deep = name in ("cnn", "gru")
    transform = aligned if deep else features
    start = time.perf_counter()
    x = transform(subset(raw, a))
    v = transform(subset(raw, b))
    device = "cpu"
    if deep:
        if c["device"] != "cpu" and torch.backends.mps.is_available():
            device = "mps"
        try:
            bundle, history = temporal(name, x, y[a], v, y[b], c, device)
        except (RuntimeError, NotImplementedError) as err:
            if device == "cpu":
                raise
            print("Retry on CPU", err)
            device = "cpu"
            bundle, history = temporal(name, x, y[a], v, y[b], c, device)
        selected = int(np.argmax(history)) + 1
    else:
        history = []
        for depth in [None] if name == "dummy" else c["depths"]:
            candidate = classical(name, x, y[a], c, depth)
            result = score(y[b], candidate.predict(v))
            if not history or result > max(history):
                bundle, selected = candidate, depth
            history.append(result)
    elapsed = time.perf_counter() - start
    path = OUT / f"{name}.joblib"
    joblib.dump(bundle, path)
    if deep:
        v = (v - bundle.mean) / bundle.scale
    np.testing.assert_array_equal(restore(name).predict(v), bundle.predict(v))
    info = dict(
        device=device,
        seconds=elapsed,
        bytes=path.stat().st_size,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
        history=history,
        selected=selected,
        config=c,
    )
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=2))
    print(name, device, selected, max(history), elapsed, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    c = config()
    if len(sys.argv) > 1:
        fit(sys.argv[1], c)
    else:
        for name in c["models"]:
            subprocess.run([sys.executable, "-m", "faultsense.train", name], check=True)
