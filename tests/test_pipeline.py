import asyncio

import httpx
import numpy as np
import pytest

from faultsense import api
from faultsense.data import LEVELS, RATES
from faultsense.evaluate import metrics
from faultsense.features import aligned, features
from faultsense.models import Bundle, Temporal
from faultsense.stress import perturb
from faultsense.train import classical, config, temporal


@pytest.fixture
def raw():
    rng = np.random.default_rng(7)
    return {s: rng.normal(size=(4, 60 * r)).astype("f") for s, r in RATES.items()}


@pytest.mark.parametrize("name", ["cnn", "gru"])
def test_temporal(name, raw, tmp_path, monkeypatch):
    import faultsense.train as training

    monkeypatch.setattr(training, "OUT", tmp_path)
    x = aligned(raw)
    y = np.column_stack([np.arange(4) % len(levels) for levels in LEVELS.values()])
    b, hist = temporal(name, x, y, x + 100, y, {**config(), "epochs": 2}, "cpu")
    assert len(hist) == 2
    np.testing.assert_allclose(b.mean, x.mean((0, 2), keepdims=True))
    assert b.predict(b.transform(raw)).shape == (4, 4)


@pytest.mark.parametrize("name", ["forest", "xgb"])
def test_trees(name, raw):
    x = features(raw)
    y = np.column_stack([np.arange(4) % len(levels) for levels in LEVELS.values()])
    b = classical(name, x, y, {**config(), "trees": 2}, 2)
    one = b.transform({k: v[:1] for k, v in raw.items()})
    np.testing.assert_allclose(one, x[:1], atol=1e-6)
    assert b.predict(one).shape == (1, 4)


def test_api(raw, monkeypatch):
    loads = []

    def stub(name):
        loads.append(name)
        return Bundle(
            "cnn",
            Temporal("cnn").eval(),
            np.zeros((1, 17, 1), "f"),
            np.ones((1, 17, 1), "f"),
        )

    monkeypatch.setattr(api, "restore", stub)
    monkeypatch.setenv("FAULTSENSE_MODEL", "cnn")
    sensors = {s: v[0].tolist() for s, v in raw.items()}

    async def exercise():
        async with (
            api.lifespan(api.app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api.app), base_url="http://test"
            ) as client,
        ):
            assert (await client.get("/health")).json()["status"] == "ok"
            assert (await client.post("/predict", content="{")).status_code == 422
            for bad in [
                {},
                {**sensors, "extra": []},
                {**sensors, "VS1": [0]},
                {**sensors, "VS1": ["0"] * 60},
            ]:
                assert (
                    await client.post("/predict", json={"sensors": bad})
                ).status_code == 422
            result = (await client.post("/predict", json={"sensors": sensors})).json()
            for name, levels in LEVELS.items():
                p = result["components"][name]
                assert p["condition"] in levels and 0 <= p["confidence"] <= 1

    asyncio.run(exercise())
    assert loads == ["cnn"]


def test_false_alarm():
    r = metrics(np.array([0, 0, 1, 1]), np.array([1, 0, 1, 1]), [100, 20])
    assert r["false_alarm"] == 0.5


def test_missing(raw):
    x = perturb(
        raw,
        {s: (0, 1) for s in raw},
        "missing",
        np.random.default_rng(0),
        {"missing": 1},
    )
    assert all(not np.any(v) for v in x.values())
    assert raw["PS1"].any()
