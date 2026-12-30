# Hydraulic condition benchmark

**Decision.** Use depth-4 XGBoost for the local full-cycle prototype. It led on validation. The forest was effectively tied on the final test and raised fewer false alarms on healthy valves and accumulators. Consider the CNN when memory for weights or noisy measurements matter more than accumulator grading. None of these measurements establishes safety or performance on another rig.

## What the split measures

UCI 447 has 2,205 one-minute load cycles from one rig. The final fifth contains only the full-efficiency cooler setting. A chronological holdout cannot assess recognition of all cooler grades. Random cycle sampling would mix repeated settings. We instead grouped by all four severity labels together, ignoring stability. A seeded search over 3,000 allocations minimizes squared error from target marginal class fractions of 2/3, 1/6 and 1/6, subject to full coverage. No sensor values or scores enter this choice. Some groups are unusually large.

| Partition | Settings | Cycles | Cooler | Valve | Pump | Accumulator |
|---|---:|---:|---|---|---|---|
| Train | 96 | 1,628 | 525/557/546 | 858/260/240/270 | 903/326/399 | 444/246/264/674 |
| Validation | 24 | 298 | 124/92/82 | 138/50/70/40 | 195/73/30 | 83/60/84/71 |
| Test | 24 | 279 | 92/83/104 | 129/50/50/50 | 123/93/63 | 72/93/51/63 |

Counts follow the healthy-to-severe order in the [README](../README.md). All windows inherit their parent split. Thermal history and neighboring cycles with different settings can still be correlated. This experiment measures unseen combinations under the same load program. It cannot establish prospective forecasting performance, robustness to a new machine or the time until failure.

### Training observations

- The stability flag marks 659 of 1,628 cycles as potentially transitional. We retained them and excluded the flag and row number from the predictors.
- TS1 and TS2 cycle means correlate at 0.9993. CE and CP correlate at 0.9672. Correlated channels complicate attribution.
- PS2 cycle means have 10th, 50th and 90th percentiles of 106.3, 107.6 and 122.5 bar. During seconds 9–10, mean PS2 falls from 82.9 through 74.6 and 62.3 to 46.4 bar as valve condition worsens. Averaging the whole cycle hides part of this separation. Other component settings can confound these averages.

![Training distributions and pressure traces](training.png)

## Frozen test results

Each component contributes equally to the primary score, the average of its class-macro F1 scores. This gives minority grades weight even when the healthy state dominates. Precision and recall are also macro averages. Weighted F1 uses class support within each component. Accuracy is averaged over the four decisions.

| Model | Validation F1 | Test F1 | Bootstrap 2.5–97.5% | Accuracy | Precision | Recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | .169 | .152 | .119–.178 | .357 | .105 | .292 | .195 |
| Forest | .950 | .945 | .907–.974 | .948 | .943 | .949 | .948 |
| XGBoost | .971 | .946 | .907–.973 | .948 | .944 | .951 | .948 |
| CNN | .926 | .919 | .866–.959 | .927 | .925 | .925 | .926 |
| GRU | .748 | .711 | .652–.749 | .711 | .730 | .734 | .704 |

Bootstrap ranges resample the 24 complete test settings with replacement 1,000 times, fixing absent-grade F1 at zero. They describe sensitivity to setting composition, with potential downward bias for missing grades. There are too few independent settings to claim a meaningful lead for XGBoost over the forest.

Across validation seeds 447, 448 and 449, the forest ranged from .942 to .950, XGBoost stayed at .971, CNN varied from .869 to .926 and GRU from .724 to .748. Tree depths stayed fixed and temporal runs used the same early-stopping rule. The primary seed was 447 throughout. Only that seed went to test.

| Component macro F1 | Cooler | Valve | Pump | Accumulator |
|---|---:|---:|---:|---:|
| Majority | .153 | .158 | .204 | .092 |
| Forest | 1.000 | .966 | .984 | .831 |
| XGBoost | 1.000 | .954 | 1.000 | .831 |
| CNN | 1.000 | .983 | .997 | .696 |
| GRU | 1.000 | .574 | .946 | .326 |

**Failure modes.** XGBoost made at least one wrong decision in 20/39 transitional cycles versus 36/240 stable cycles. The subsets have different operating mixes. Of 51 true 100-bar accumulator examples, 14 were predicted as 90 bar. Among healthy components, XGBoost flagged 14/129 valves and 8/72 accumulators as degraded, versus 7/129 and 1/72 for the forest. Both XGBoost cooler and pump false alarm rates were zero in this sample. Perfect scores on a single rig may reflect the experimental schedule or derived efficiency channels.

[Per-class metrics, support, false alarms and raw counts](metrics.json) · [Training histories, timing, repetitions, SHAP and stress scores](experiments.json)

![Test confusion matrices with row-normalized shading and cycle counts](confusion.png)

## Cost on Apple Silicon

Local macOS ARM64 CPU, Python 3.12, two compute threads requested, MPS unavailable in the execution session. Fit wall time includes feature construction and validation search, excluding imports and serialization. Peak resident memory covers the training process through reload, including native libraries and mapped files. It excludes GPU allocations. Bundle sizes use serialized joblib files. Latency includes transformation and prediction for one cycle with resident weights, excluding HTTP and JSON. Five warmups preceded 50 timed cycles.

| System | Fit seconds | Peak MiB | Bundle bytes | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Majority | 2.36 | 953 | 1,350 | 1.80 | 2.02 |
| Forest | 2.80 | 973 | 2,030,687 | 54.47 | 55.39 |
| XGBoost | 4.91 | 1,122 | 1,100,106 | 1.91 | 2.00 |
| CNN | 8.33 | 1,034 | 35,810 | .132 | .150 |
| GRU | 4.36 | 1,014 | 27,090 | .329 | .345 |

The baseline passes through the same feature extractor. Forest latency includes parallel dispatch for four separate estimators. All timings reflect this implementation and machine. CNN ONNX maximum absolute logit error was 1.48 × 10⁻⁵ across 32 validation examples.

## Validation challenges

Same cycles and perturbations across systems. Noise adds independent Gaussian samples with standard deviation 5% of each channel's training standard deviation. Missingness removes 5% of individual readings independently and linearly interpolates within the cycle, extending endpoints. Values show mean ± population SD for three perturbation draws. Dropout replaces channels with training means. Prefix trials keep full-cycle weights and pass only the first 15 or 30 seconds. Only the last two rows refit classifiers.

| Input | Forest | XGBoost | CNN | GRU |
|---|---:|---:|---:|---:|
| Clean | .950 | .971 | .926 | .748 |
| Noise | .891 ± .007 | .821 ± .004 | .924 ± .002 | .749 ± .001 |
| Missing | .931 ± .004 | .954 ± .001 | .917 ± .003 | .739 ± .002 |
| PS2 lost | .856 | .743 | .467 | .683 |
| CE, CP and SE lost | .609 | .776 | .413 | .368 |
| First 30 s | .470 | .507 | .783 | .559 |
| First 15 s | .397 | .540 | .837 | .480 |
| Mean, SD, min and max refit | .802 | .851 | — | — |
| Physical channels refit | .919 | .958 | — | — |

The CNN averages high-rate samples before learning, which may damp independent noise. It remains vulnerable to whole-channel failures. Shortening windows changes both the load phases observed and feature distributions. The prefix scores do not establish the best window length for a retrained model.

## What drove XGBoost

Native TreeSHAP contributions measure raw class margins. We average absolute contributions over validation cycles and classes, exclude the bias and sum features per sensor. These rankings describe the fitted model and carry no causal interpretation.

| Target | Leading sensor | Leading feature | Interpretation |
|---|---|---|---|
| Cooler | CP | CE mean | Derived cooling measures track the target closely. Verify their availability and derivation before transfer. |
| Valve | PS2 | PS2 skewness | The pressure distribution captures switching behavior. Losing PS2 cuts overall XGBoost F1 by .228. |
| Pump | FS1 | SE RMS | Flow and aggregate efficiency both contribute. The physical-only refit is worth testing on other rigs. |
| Accumulator | FS1 | FS1 skewness | Flow and pressure dynamics share importance. Adjacent pressure grades still overlap. |

For a rig lacking derived channels, train on the available physical channels from the start. Masking CE, CP and SE after fitting scored .776, compared with .958 after refitting. A new rig, a separate acquisition session and calibrated alarm thresholds would be needed before operational use.
