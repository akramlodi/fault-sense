import argparse
import time

import httpx

from .data import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    x, _, f = load()
    with httpx.Client(base_url=args.url, timeout=15) as client:
        print(client.get("/health").raise_for_status().json())
        for i, idx in enumerate(f["val"][: args.count]):
            if i:
                time.sleep(args.interval)
            payload = {"sensors": {s: v[idx].tolist() for s, v in x.items()}}
            print(idx, client.post("/predict", json=payload).raise_for_status().json())


if __name__ == "__main__":
    main()
