from dataclasses import dataclass

import joblib
import numpy as np
import torch
from torch import nn

from .data import LEVELS, OUT, RATES
from .features import aligned, features

WIDTHS = list(map(len, LEVELS.values()))


class Temporal(nn.Module):
    def __init__(self, name, dropout=0.15):
        super().__init__()
        self.recurrent = name == "gru"
        self.encoder = (
            nn.GRU(len(RATES), 32, batch_first=True)
            if self.recurrent
            else nn.Sequential(
                nn.Conv1d(len(RATES), 32, 5, padding=2),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Conv1d(32, 32, 3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(),
            )
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, sum(WIDTHS)))

    def forward(self, x):
        if self.recurrent:
            x = self.encoder(x.transpose(1, 2))[0].transpose(1, 2)
        else:
            x = self.encoder(x)
        return self.head(torch.cat((x.mean(2), x.amax(2)), 1))


@dataclass
class Bundle:
    name: str
    model: object
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    version: str = "0.1.0"

    def transform(self, raw):
        if self.mean is None:
            return features(raw)
        return (aligned(raw) - self.mean) / self.scale

    @torch.inference_mode()
    def probabilities(self, x):
        if self.mean is None:
            return [m.predict_proba(x) for m in self.model]
        logits = self.model(torch.from_numpy(x))
        return [part.softmax(1).numpy() for part in logits.split(WIDTHS, 1)]

    def predict(self, x):
        return np.column_stack([p.argmax(1) for p in self.probabilities(x)])


def restore(name):
    # Only load locally trained, trusted bundles.
    b = joblib.load(OUT / f"{name}.joblib")
    if b.version != "0.1.0" or b.name != name:
        raise ValueError("Incompatible model")
    return b
