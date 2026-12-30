"""Export a single-cycle CNN including normalization, after 1 Hz alignment."""

import numpy as np
import onnxruntime as ort
import torch

from .data import OUT, load, subset
from .features import aligned
from .models import restore


class Normalized(torch.nn.Module):
    def __init__(self, b):
        super().__init__()
        self.net = b.model
        self.register_buffer("mean", torch.from_numpy(b.mean))
        self.register_buffer("scale", torch.from_numpy(b.scale))

    def forward(self, x):
        return self.net((x - self.mean) / self.scale)


def main():
    x, _, f = load()
    raw = subset(x, f["val"][:32])
    b = restore("cnn")
    net = Normalized(b).eval()
    samples = aligned(raw)
    path = OUT / "cnn.onnx"
    torch.onnx.export(
        net,
        torch.from_numpy(samples[:1]),
        str(path),
        input_names=["aligned"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = np.vstack(
        [session.run(None, {"aligned": row[None]})[0] for row in samples]
    )
    with torch.no_grad():
        reference = b.model(torch.from_numpy(b.transform(raw))).numpy()
    np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-5)
    print("Maximum logit error", abs(actual - reference).max())


if __name__ == "__main__":
    main()
