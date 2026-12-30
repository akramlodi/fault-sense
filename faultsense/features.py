"""All operations are per cycle. The caller supplies complete native-rate records."""

import numpy as np
from scipy.fft import rfft

from .data import RATES

STATS = "mean std min max rms variance skew excess_kurt roll5_max roll5_std_max abs_gradient slope peak_hz ac_energy".split()


def aligned(raw, seconds=60):
    return np.stack(
        [
            raw[s][:, : seconds * r].reshape(-1, seconds, r).mean(2, dtype=np.float64)
            for s, r in RATES.items()
        ],
        axis=1,
    ).astype("f")


def channel(x, hz):
    x = x.astype(float)
    n = x.shape[1]
    mean = x.mean(1)
    d = x - mean[:, None]
    std = d.std(1)
    z = d / np.maximum(std[:, None], 1e-10)
    t = (np.arange(n) - (n - 1) / 2) / hz
    windows = np.lib.stride_tricks.sliding_window_view(
        x.reshape(len(x), -1, hz).mean(2), 5, axis=1
    )
    power = abs(rfft(d)[:, 1:] / n) ** 2
    peak = np.where(std > 1e-10, (power.argmax(1) + 1) * hz / n, 0)
    energy = 2 * power.sum(1) - (power[:, -1] if n % 2 == 0 else 0)
    return np.column_stack(
        [
            mean,
            std,
            x.min(1),
            x.max(1),
            np.sqrt((x * x).mean(1)),
            std**2,
            (z**3).mean(1),
            (z**4).mean(1) - 3,
            windows.mean(2).max(1),
            windows.std(2).max(1),
            abs(np.diff(x)).mean(1) * hz,
            (d * t).sum(1) / (t @ t),
            peak,
            energy,
        ]
    )


def features(raw, seconds=60):
    blocks = []
    for s, r in RATES.items():
        x = raw[s][:, : seconds * r]
        blocks.append(
            np.vstack([channel(x[i : i + 128], r) for i in range(0, len(x), 128)])
        )
    return np.hstack(blocks).astype("f")
