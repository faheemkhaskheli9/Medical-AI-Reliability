# Phase 5 — Uncertainty adapters, matched-coverage selective prediction (R05), and MedMNIST-C adapter

Backlog: REL-012, REL-013, and MedMNIST-C archive adapter, IN PROGRESS.

## Plan
1. **MedMNIST-C archive adapter (`medmnistc.py`):** load verified local Zenodo 11471504 zip archives (`<dataset>/<corruption>.npz`, 5 contiguous severity blocks in `test_images`/`test_labels`), enforcing SHA-256, explicit `--confirm-data-terms`, zip path-traversal checks, exact label alignment with the clean test split, and deterministic area-average downsampling when source resolution (e.g., 224×224) exceeds TinyCNN's 28×28 evaluation resolution. Keep official MedMNIST-C corruptions strictly separate from custom corruptions.
2. **Uncertainty adapters (`uncertainty.py`):** evaluate `SingleModelAdapter`, deterministic test-time feature-map `MCDropoutAdapter`, and `TinyCNNEnsemble` (raw and validation-only temperature-calibrated) under a unified score-orientation contract (higher selection score = more certain).
3. **Selective prediction (`metrics.py`, `selective_experiment.py`):** compare validation-locked fixed thresholds against retrospective tie-aware matched-coverage risk at 80% target coverage and AURC across `confidence`, `neg_entropy`, `neg_mutual_information`, and `neg_member_std`.

## Reproduce
Synthetic toy pilot:
```bash
rel run selective --output runs/selective-toy
```

Verified local MedMNIST + MedMNIST-C archive (after acquiring both via `python -m medical_reliability.acquire`):
```bash
rel run selective \
  --dataset data/breastmnist/breastmnist.npz --sha256 <CLEAN_SHA256> --confirm-data-terms \
  --medmnistc data/breastmnist-c/breastmnist.zip --medmnistc-sha256 <MEDMNISTC_SHA256> \
  --output runs/selective-breastmnist-c
```

## Measured synthetic toy findings (seed=41, 5-member ensemble, 16 MC passes, 80 test images)
- **Clean (`sev=0`):** all models and uncertainty scores achieve 0.000 accepted error at both fixed validation thresholds and matched 80% coverage (AURC 0.000).
- **Severe noise (`noise sev=3`):** at matched 80% coverage, `mc_dropout_raw` (`neg_member_std`) reduces accepted error from `0.250` (`single_raw` confidence, AURC `0.109`) to `0.203` (AURC `0.077`). In contrast, `ensemble_raw` (`neg_mutual_information`) worsens matched error to `0.391` (AURC `0.660`) because ensemble members agree on some misclassified noisy samples.
- **Contrast shift (`contrast sev=1..3`):** neither MC dropout nor a 5-member ensemble resolves the contrast-shift collapse under fixed validation thresholds (86–100% accepted at 42–50% error). Per-member validation temperature scaling (`ensemble_calibrated`) saturates shifted probabilities into ties, forcing tie-aware matched coverage to `1.000` (AURC `0.500` vs `0.157` raw).

## Verification and adversarial review
- Offline unit tests: 21 passed (including 28×28 and 56×56→28×28 MedMNIST-C zip fixtures, traversal/hash/label-mismatch rejection, entropy/MI decomposition, tie-aware matched coverage, and group abstention).
- **Limitations:** tiny NumPy CNN, single synthetic seed, custom corruptions only in the measured run above (real MedMNIST-C archive still requires local download where Zenodo is reachable), no patient/site grouping metadata, and retrospective matched coverage is not deployable without test-time score quantiles. Supports H2's caveat that uncertainty-based rejection benefits can vanish under systematic distribution shift.
