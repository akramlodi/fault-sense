"""Collect small, reviewable experiment records separately from local weights."""

import json
from pathlib import Path

from .data import OUT
from .train import config


def main():
    names = [*config()["models"], "shap", "stress", "seeds"]
    records = {
        name: json.loads((OUT / f"{name}.json").read_text()) for name in sorted(names)
    }
    Path("docs/experiments.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
