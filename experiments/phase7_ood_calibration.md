# Phase 7 — OOD vs. error detection (R06, REL-014) and multi-calibrator shift comparison

Backlog: REL-014, IN PROGRESS.

## Plan
1. **OOD detector baselines (`ood.py`):** compare `neg_confidence`, `predictive_entropy`, `neg_energy` (symmetric binary free energy), and penultimate-feature class-conditional `mahalanobis` (fit strictly on `train` pooled CNN features) with explicit score orientation (`higher_means_positive`).
2. **Separate OOD vs. error detection:** evaluate every detector separately on `ood_detection` (`is_ood=1` vs clean ID) and `error_detection` (`is_error=1` misclassifications in the ID+shifted pool), reporting AUROC, AUPRC, and exact tie-aware `FPR@95%TPR`.
3. **Multi-calibrator shift comparison (`calibration.py`):** compare validation-only `temperature`, `platt` (L2-regularized affine logit scaling), and `isotonic` regression against `raw` on clean and shifted conditions.

## Reproduce
```bash
rel run ood --output runs/ood-toy
```
Also accepts `--dataset <npz> --sha256 <sha256> --confirm-data-terms` for verified local binary NPZ datasets.

## Measured synthetic pilot results (seed=41, 80 ID + 80 OOD per condition)
### OOD detection vs. individual error detection
| Condition | Detector | OOD AUROC | OOD FPR@95%TPR | Error AUROC | Error FPR@95%TPR |
|---|---|---|---|---|---|
| `noise_3` | `neg_confidence` / `neg_energy` | 0.625 / 0.500 | 1.000 / 1.000 | 0.919 / 0.919 | 0.118 / 0.118 |
| `noise_3` | `mahalanobis` | **1.000** | **0.000** | **0.952** | **0.103** |
| `blur_3` | `mahalanobis` | **1.000** | **0.000** | *undefined (0 errors)* | — |
| `contrast_3` | `neg_confidence` / `neg_energy` | 0.250 / 0.000 | 1.000 / 1.000 | 0.333 / 0.333 | 1.000 / 0.667 |
| `contrast_3` | `mahalanobis` | **1.000** | **0.000** | **0.667** | **0.333** |
| `far_ood_uniform` | `neg_confidence` / `neg_energy` | 0.250 / 0.000 | 1.000 / 1.000 | — | — |
| `far_ood_uniform` | `mahalanobis` | **1.000** | **0.000** | — | — |

### Calibration comparison under shift
| Condition | `raw` Brier (AUROC) | `temperature` Brier (AUROC) | `platt` Brier (AUROC) | `isotonic` Brier (AUROC) |
|---|---|---|---|---|
| `clean` | 0.0406 (1.000) | 0.0000 (1.000) | 0.0000 (1.000) | 0.0000 (1.000) |
| `noise_3` | 0.1354 (1.000) | 0.2614 (1.000) | **0.0392** (1.000) | 0.0890 (1.000) |
| `contrast_1` | 0.3427 (1.000) | 0.5000 (1.000) | 0.4978 (1.000) | 0.4367 (1.000) |
| `contrast_3` | 0.5000 (1.000) | 0.5000 (**0.500**) | 0.5000 (**0.500**) | 0.5000 (**0.500**) |

## Verification and adversarial review
- Unit tests: 27 passed (`test_ood_calibration.py` verifies Platt/isotonic calibration improvement, energy symmetry, Mahalanobis OOD AUROC/FPR95, single-class undefined handling, and CLI smoke).
- **Interpretation:** logit-only OOD scores fail under contrast shift and far-OOD because shifted logits saturate above ID magnitudes, whereas penultimate-feature Mahalanobis detects the shift cleanly (`AUROC=1.000, FPR95=0.000`). However, OOD detection does not equal error detection (`blur_3` has 0 errors; `contrast_3` error AUROC is `0.667`). Under `contrast_3`, all three validation-fitted calibrators saturate shifted probabilities and drop AUROC from `1.000` to `0.500`.
- **Limitations:** tiny 6-filter NumPy CNN on synthetic shapes; not external hospital-site OOD (WILDS Camelyon17 remains REL-010/011).
