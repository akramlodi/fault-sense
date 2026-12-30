# FaultSense

Classify cooler efficiency, valve switching, pump leakage and accumulator pressure from one minute of hydraulic telemetry. FaultSense trains and serves five model families locally on Apple Silicon or CPU.

**Condition-monitoring research prototype. Unsuitable for safety-critical diagnosis or automatic control.** Performance was measured on one stationary test rig. The models classify existing conditions and provide no remaining-life forecast.

[Experimental report](docs/REPORT.md) · [Class metrics](docs/metrics.json) · [Run records](docs/experiments.json) · [Roadmap](ROADMAP.md)

## Results at a glance

The test set holds out 24 complete combinations of component conditions across 279 cycles. Macro F1 gives each class equal weight within its component, then averages the four components.

| System | Validation macro F1 | Test macro F1 | Single-cycle CPU p50 |
|---|---:|---:|---:|
| Majority vote by training frequency | .169 | .152 | 1.80 ms |
| Random Forest | .950 | .945 | 54.47 ms |
| XGBoost | .971 | .946 | 1.91 ms |
| 1D CNN | .926 | .919 | 0.132 ms |
| GRU | .748 | .711 | 0.329 ms |

XGBoost is the default based on validation. Its test lead over the forest was only .001. The forest had fewer false alarms on valves and accumulators. The CNN was fastest and tolerated injected Gaussian noise best among the higher-scoring systems. XGBoost missed at least one grade on 20/39 potentially transitional cycles versus 36/240 stable cycles. See the report for confounding factors, class imbalance and the timing protocol.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Git. Use a POSIX shell from the repository root. Python 3.12 is pinned. On macOS, if XGBoost reports a missing libomp.dylib, install libomp with Homebrew. The Linux lock uses CPU PyTorch wheels.

```bash
git clone https://github.com/akramlodi/fault-sense.git
cd fault-sense
uv sync --locked
source .venv/bin/activate
export OMP_NUM_THREADS=2
python -m faultsense.data
python -m faultsense.explore
python -m faultsense.train
python -m faultsense.stress
python -m faultsense.repeat
python -m faultsense.snapshot
python -m faultsense.export
# Run after model and experiment choices are frozen
python -m faultsense.evaluate
```

For a short service demo, run data preparation and `python -m faultsense.train xgb` alone. The full comparison expects all five names in [config.toml](config.toml). Re-running training overwrites local bundles. Stress, repeat and export use validation data. Snapshot collects the run records. Explore, snapshot and evaluate refresh the small figures and JSON under docs. The narrative report describes the original run.

Set `device = "cpu"` to match the reported CPU runs. The default auto setting tries MPS when available and retries on CPU if an operation fails. The published run did not exercise MPS. Seeds reduce variation, but different devices and native libraries can still produce different fits. No CUDA or cloud account is required.

## Architecture

```text
UCI ZIP → digest + matrix checks → native float32 arrays + profile
                                  ↓ group by four condition labels
                      train / validation / held-out test
                       ├── 238 cycle features → prior / forest / XGBoost
                       └── 17 × 60 sequence → CNN / GRU → four heads
                                 ↓ trusted versioned bundles
                  offline evaluation | FastAPI | CNN ONNX export
```

- [Data](faultsense/data.py) downloads the archive, checks SHA-256, reads only named members and verifies shapes, finite values and label domains. It stores memory-mapped arrays and a zero-based split manifest under data. Stable and transitional repeats of a setting stay together. A chronological tail would contain only one cooler grade. Adjacent settings can still share thermal history.
- [Features](faultsense/features.py) computes mean, SD, extrema, RMS, variance, skew, excess kurtosis, maximum five-second rolling mean and SD, mean absolute gradient, least-squares slope, dominant non-DC frequency and normalized spectral energy. Rolling windows operate on one-second means. FFT uses native rates. Integrated AC energy equals variance by Parseval's identity and is redundant. The basic-feature ablation tests a smaller set.
- [Training](faultsense/train.py) uses independent classical estimators for different class sets and imbalance. The majority baseline uses empirical priors. Forest and XGBoost compare depths 4 and 8 with 80 trees and inverse-frequency weighting. Temporal models average each channel into common one-second bins, losing subsecond detail. Training-only channel means and scales travel with the bundle. A shared 32-channel encoder pools time by mean and max, followed by dropout and four slices of logits. AdamW minimizes summed weighted cross-entropy with validation early stopping. Best weights and run histories stay under artifacts.
- [Evaluation](faultsense/evaluate.py) measures fixed checkpoints. [Stress tests](faultsense/stress.py) use identical corruptions across models and native XGBoost TreeSHAP. [Repetitions](faultsense/repeat.py) isolate secondary checkpoints in temporary directories.

## Dataset and contract

Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze (2015), [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [UCI documentation](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) and the archive's documentation.txt describe the cyclic load experiment. This project converts tab-delimited matrices to arrays, derives features, groups cycles and produces aggregate plots. The dataset is downloaded separately.

Each request contains one synchronized 60-second cycle, with samples in time order. The 17 case-sensitive channels total 43,680 readings. Use this order for ONNX input.

| Channels | Units | Hz | Values per channel |
|---|---|---:|---:|
| PS1–PS6, EPS1 | bar, W | 100 | 6,000 |
| FS1, FS2 | L/min | 10 | 600 |
| TS1–TS4, VS1 | °C, mm/s | 1 | 60 |
| CE, CP, SE | %, kW, % | 1 | 60 |

| Output | Native values from healthy to severe |
|---|---|
| cooler | 100, 20, 3 percent efficiency |
| valve | 100, 90, 80, 73 percent switching condition |
| pump | 0 none, 1 weak, 2 severe internal leakage |
| accumulator | 130, 115, 100, 90 bar |

The fifth profile column flags possibly unsettled conditions and is excluded from predictors. Grade codes are categorical. No ordinal distance penalty is applied.

## Serve and replay

```bash
# Terminal 1, from the repository root
.venv/bin/uvicorn faultsense.api:app --host 127.0.0.1 --port 8000
# Terminal 2
curl http://127.0.0.1:8000/health
.venv/bin/python -m faultsense.replay --count 3 --interval 1
```

Set FAULTSENSE_MODEL to xgb, forest, cnn, gru or dummy before starting. The service loads one trusted local joblib bundle on startup. Never load untrusted pickle or joblib files. Version 0.1.0 identifies the bundle schema. Retain the matching config, JSON run record and Git revision when transferring weights.

POST /predict expects a JSON object with one `sensors` field mapping each channel to a numeric array. Replay builds complete requests from validation rows. Missing keys, extra fields, wrong lengths, nonfinite readings and magnitudes above 10⁹ return HTTP 422. This bound guards numerical operations and does not validate physical plausibility. The API rejects partial cycles. Offline interpolation experiments are separate. Scores are uncalibrated maximum class probabilities. Logged handler time includes array conversion, preprocessing and scoring and excludes request parsing and transport.

Example from local replay, rounded for display

```json
{
  "model": "xgb", "version": "0.1.0", "latency_ms": 4.946,
  "components": {
    "cooler": {"condition": 3, "confidence": 0.9983},
    "valve": {"condition": 80, "confidence": 0.9271},
    "pump": {"condition": 0, "confidence": 0.9995},
    "accumulator": {"condition": 130, "confidence": 0.9970}
  }
}
```

### Export and container

The CNN exporter writes artifacts/cnn.onnx with a float32 input named aligned of shape [1,17,60]. Apply `faultsense.features.aligned` first. Normalization is embedded. Split the 14 raw logits into widths 3, 4, 3 and 4 in the order above and apply softmax separately. The exporter verifies 32 validation cycles against PyTorch. The pinned exporter uses the legacy TorchScript path.

```bash
docker build -t faultsense .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" faultsense
```

The container runs as a nonroot user and needs readable model files. Docker was unavailable for local verification. Keep this unauthenticated prototype on loopback.

## Development

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

Tests use synthetic inputs without a dataset download. GitHub Actions runs the same checks. The code is licensed under [MIT](LICENSE). The UCI data retains its separate attribution license.
