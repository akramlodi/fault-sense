# FaultSense implementation plan

Target budget 7–10 focused days on a 16 GB Apple Silicon laptop. Each stage has an executable acceptance check.

| Stage | Deliverable | Acceptance |
|---|---|---|
| 1 · Data | Locked environment, UCI loader and group manifest | Verify digest, 2,205 complete cycles, valid labels, no shared condition tuple, every class represented |
| 2 · Signals | Train-only EDA, native features and aligned sequences | Check FFT units, shapes and batch/online agreement |
| 3 · Fit | Independent classical heads and shared temporal encoders | Five reloadable systems, weighted losses, validation selection and saved histories |
| 4 · Benchmark | Frozen test report and validation stress tests | Per-class metrics, cost, error analysis and sensor attribution |
| 5 · Serve | Versioned bundles, ONNX, HTTP and replay | Numerical parity, invalid input rejected, live replay succeeds |
| 6 · Release | CI, container recipe, README and report | Local lint and tests pass, generated assets excluded |

## Design record

The checkout had no commits. The original UCI documentation and profile show a fixed load program with cooler regimes ordered in long runs. A chronological tail lacks cooler coverage. Group repeated four-condition settings together even when separated in time. Select splits by label coverage and balance alone. This estimates transfer to unseen combinations on one rig. Thermal history and adjacent groups remain correlated. Keep the transition flag for analysis only. Fit transforms on train, choose by equal-weight component macro F1 on validation, evaluate fixed checkpoints on test once. Use CPU as portable reference and allow MPS for temporal fits. Keep data and fitted weights local.

## Execution log

1. Verified archive SHA-256 and 17 matrices. Split 1,628 / 298 / 279 with all grades present and 96 / 24 / 24 distinct settings.
2. Native 14-feature extractor and aligned 1 Hz path implemented. Two pytest checks passed including FFT energy and group isolation. Training plots generated.
3. CPU fits completed. Frozen choices before final testing are prior baseline, depth 8 forest, depth 4 XGBoost (service default by validation macro F1), CNN epoch 34 and GRU epoch 32. Compare all five. Use no test-driven changes.
4. Evaluated the frozen systems on 24 test settings. Stored class metrics, confusion matrices and grouped bootstrap ranges. Validation challenges and XGBoost TreeSHAP completed.
5. ONNX parity passed on 32 cycles. Local HTTP replay passed for validation rows 303–305. Nine tests passed including malformed inputs and training-only normalization.
6. Completed three validation seeds, report, README, CPU-only Linux lock, Docker recipe and CI definition. Fresh automated download reproduced every array and the split manifest exactly. Local Ruff checks and 11 tests passed. The checkout contains ignored data, environment and trained bundles. Docker, hosted CI and MPS execution remain unverified.
