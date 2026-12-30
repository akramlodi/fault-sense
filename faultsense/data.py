"""Validate the original UCI archive and preserve row identity."""

import hashlib
import json
import logging
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
SHA = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
DATA = Path("data")
OUT = Path("artifacts")
RATES = {
    s: r
    for r, names in [
        (100, "PS1 PS2 PS3 PS4 PS5 PS6 EPS1"),
        (10, "FS1 FS2"),
        (1, "TS1 TS2 TS3 TS4 VS1 CE CP SE"),
    ]
    for s in names.split()
}
# First entry always denotes healthy.
LEVELS = dict(
    cooler=[100, 20, 3],
    valve=[100, 90, 80, 73],
    pump=[0, 1, 2],
    accumulator=[130, 115, 100, 90],
)


def encode(profile):
    if profile.shape != (2205, 5) or not np.isin(profile[:, 4], [0, 1]).all():
        raise ValueError("Invalid profile")
    return np.column_stack(
        [
            [levels.index(x) for x in col]
            for levels, col in zip(LEVELS.values(), profile.T)
        ]
    )


def split(y):
    """Allocate whole combinations using only labels. Penalize uneven marginal counts."""
    groups, ids = np.unique(y, axis=0, return_inverse=True)
    rng = np.random.default_rng(447)
    indicators = np.column_stack(
        [y[:, i] == c for i, v in enumerate(LEVELS.values()) for c in range(len(v))]
    )
    counts = np.zeros((len(groups), indicators.shape[1]))
    np.add.at(counts, ids, indicators)
    best = np.inf
    result = None
    for _ in range(3000):
        parts = np.split(rng.permutation(len(groups)), [96, 120])
        sizes = np.stack([counts[p].sum(0) for p in parts])
        if sizes.min() == 0:
            continue
        loss = np.mean(
            (sizes / counts.sum(0) - np.array([[2 / 3], [1 / 6], [1 / 6]])) ** 2
        )
        if loss < best:
            best = loss
            result = parts
    if result is None:
        raise ValueError("No split with full class coverage")
    return {
        k: np.flatnonzero(np.isin(ids, p))
        for k, p in zip(("train", "val", "test"), result)
    }


def prepare():
    DATA.mkdir(exist_ok=True)
    path = DATA / "uci.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
            raise ValueError("Download digest mismatch")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected archive")
    with ZipFile(path) as z:
        profile = np.loadtxt(z.open("profile.txt"), dtype=int)
        y = encode(profile)
        folds = split(y)
        for s, r in RATES.items():
            x = np.loadtxt(z.open(s + ".txt"), dtype=np.float32)
            if x.shape != (2205, 60 * r) or not np.isfinite(x).all():
                raise ValueError(s)
            np.save(DATA / s, x)
            logging.info("%s %s", s, x.shape)
    np.save(DATA / "profile", profile)
    (DATA / "split.json").write_text(
        json.dumps({k: v.tolist() for k, v in folds.items()})
    )
    for k, v in folds.items():
        print(k, len(v), [np.bincount(col).tolist() for col in y[v].T])


def load():
    p = np.load(DATA / "profile.npy")
    folds = {
        k: np.array(v) for k, v in json.loads((DATA / "split.json").read_text()).items()
    }
    return (
        {s: np.load(DATA / (s + ".npy"), mmap_mode="r") for s in RATES},
        encode(p),
        folds,
    )


def subset(x, idx):
    return {s: v[idx] for s, v in x.items()}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prepare()
