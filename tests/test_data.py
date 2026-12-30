from itertools import product

import numpy as np

from faultsense.data import LEVELS, RATES, split
from faultsense.features import aligned, channel, features


def test_groups():
    y = np.repeat(list(product(*(range(len(v)) for v in LEVELS.values()))), 2, axis=0)
    folds = split(y)
    assert sorted(np.concatenate(list(folds.values()))) == list(range(len(y)))
    seen = set()
    for idx in folds.values():
        groups = set(map(tuple, y[idx]))
        assert not seen.intersection(groups)
        seen.update(groups)
        for col, levels in zip(y[idx].T, LEVELS.values()):
            assert len(set(col)) == len(levels)


def test_signal():
    a = np.sin(2 * np.pi * 4 * np.arange(6000) / 100)
    np.testing.assert_allclose(channel(a[None], 100)[0, -2:], [4, 0.5])
    raw = {s: np.ones((2, r * 60)) for s, r in RATES.items()}
    assert aligned(raw).shape == (2, 17, 60)
    x = features(raw)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[:1], features({s: v[:1] for s, v in raw.items()}))


def test_profile_rejects_unknown_grades():
    import pytest

    from faultsense.data import encode

    profile = np.tile([100, 100, 0, 130, 0], (2205, 1))
    assert not encode(profile).any()
    for col in range(5):
        invalid = profile.copy()
        invalid[11, col] = -1
        with pytest.raises(ValueError):
            encode(invalid)


def test_bad_archive_is_rejected(tmp_path, monkeypatch):
    import pytest

    from faultsense import data

    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "uci.zip").write_bytes(b"broken")
    with pytest.raises(ValueError, match="archive"):
        data.prepare()
