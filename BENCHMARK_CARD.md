# Medical AI Reliability — Benchmark Card (v0.2.x Research Pilot)

> **Intended use & clinical boundary:** Research testbed for measuring discrimination, calibration, uncertainty, selective prediction, drift monitoring, and release regression checks under distribution shift. **Not clinical decision support, not a medical device, and no claim of clinical safety or deployment readiness.**

## 1. Benchmark Suite Overview
| Experiment | CLI command | Data | Models & controls | Primary metrics (reported separately) |
|---|---|---|---|---|
| **Synthetic shift pilot (v0.1.0)** | `rel run synthetic --profile toy --output runs/rel-toy` | Synthetic 3-feature tabular across 7 conditions (`clean`, `output_null`, 3 `covariate` levels, `prior`, `conditional`) | Over-scaled logistic baseline + validation-only temperature scaling | AUROC, AUPRC, confusion matrix at locked threshold, Brier, NLL, 10-bin ECE, tie-aware risk-coverage & AURC |
| **Image corruption pilot (Phase 2)** | `rel run image --profile toy --output runs/image-pilot` | Synthetic 28×28 shapes (clean + 3 severities of noise, blur, contrast) or verified local binary NPZ (MedMNIST) | Tiny NumPy CNN (raw + validation-only temperature scaling) | Discrimination, calibration, locked-threshold coverage/accepted error, AURC, paired image-level bootstrap ΔBrier |
| **Fixed-data repeatability (Phase 3)** | `rel run repeat --output runs/repeat` | Fixed synthetic data or verified local binary NPZ across training seeds (`--seeds`) | Same TinyCNN contract across training seeds | Per-seed descriptive mean, sample SD, min, max, condition-matched calibrated-minus-raw contrasts; strict input-hash lock |
| **Selective prediction & MedMNIST-C (R05, REL-012–013)** | `rel run selective --output runs/selective-toy` | Synthetic/local NPZ + custom corruptions **or** verified local MedMNIST-C zip archive (`--medmnistc`) | `single`, deterministic feature `mc_dropout`, 5-member `ensemble` (raw & validation-calibrated) | Fixed-threshold vs. tie-aware matched-coverage error (80% target), AURC, predictive entropy, mutual information, member SD, group abstention |
| **Drift monitoring replay (R07, REL-015–016)** | `rel run monitor --output runs/monitor-toy` | 20-window ordered replay across 5 scenarios (`no_shift`, `benign_output_null`, `abrupt_covariate`, `gradual_conditional`, `abrupt_conditional`) | Clean-dev-calibrated `input_ks`, `score_ks`, and `delayed_brier` (`label_delay=3`) | False-alarm rate, alert burden, detection delay (attributed to observed window `t - label_delay`), missed high-Brier windows |
| **Release regression gate (REL-017)** | `rel run release --output runs/release-toy` | Locked clean, shifted, and underpowered (`n=12`) slices | 5 planted candidates vs. frozen calibrated baseline (`GatePolicy`, `auto_deploy=False`) | Per-slice AUROC, Brier, ECE, and accepted-error deltas → `pass` / `fail` / `inconclusive` |

## 2. Measured Pilot Highlights & Representative Failure Cases
1. **Contrast-shift abstention collapse (Phase 2/3 & R05, [experiments/phase5_selective.md](experiments/phase5_selective.md)):** Under contrast loss (`sev=1..3`), AUROC remains `1.000` while the locked confidence rule accepts `100%` of images at `50%` error (`TP=40, FP=40`). Neither MC dropout nor a 5-member ensemble cures the collapse, and per-member validation temperature scaling saturates shifted scores into ties (pushing tie-aware matched coverage to `1.000` and AURC to `0.500`). Under severe noise (`noise sev=3`), MC dropout (`neg_member_std`) reduces matched-80% error (`0.203` vs `0.250`, AURC `0.077` vs `0.109`), supporting H2's caveat that uncertainty gains can vanish under shift.
2. **Input drift vs. delayed-label monitoring (R07, [experiments/phase6_monitoring_release.md](experiments/phase6_monitoring_release.md)):** `input_ks` yields a `0.60` false-alarm rate on the benign unused-feature shift (`benign_output_null`) and misses **12/12** harmful high-Brier windows under `abrupt_conditional` shift, whereas `delayed_brier` catches `abrupt_conditional` at `delay=3` (the exact `label_delay`), supporting H3.
3. **AUROC-hidden calibration regression (REL-017, [experiments/phase6_monitoring_release.md](experiments/phase6_monitoring_release.md)):** 5/5 planted candidates match expected verdicts—failing `candidate_miscalibrated_same_auroc` (`AUROC 0.844 → 0.844`, `Brier 0.163 → 0.193`) and flagging the `n=12` slice as `inconclusive`, supporting H5.

## 3. Environment & Reproducibility
- **Dependencies:** pinned in `pyproject.toml` and `requirements-lock.txt` (`numpy==2.3.5`, `scipy==1.17.0`, `scikit-learn==1.8.0`, dev `ruff==0.11.13`).
- **Provenance:** every run refuses overwrite and writes `run.json` (`git_commit`, `config_sha256`, `input_hashes`, `source_sha256`, Python/package versions, `clinical_validation: false`, explicit `limitations`).
- **Verification:** `ruff check .`, `python -m unittest discover -s tests -v`, and CI smoke checks in `.github/workflows/ci.yml`.

## 4. Literature & Prior-Art Context
See [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) and [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md). Official MedMNIST-C archives (Zenodo 11471504) are verified by MD5/SHA-256 and evaluated strictly separately from custom corruptions.

## 5. Limitations & Open Gates
- Real MedMNIST / MedMNIST-C execution (`acquire.py` implemented; Zenodo downloads blocked by HTTP 403 in some cloud VMs—use `--local-file`), WILDS Camelyon17 multi-site shift (`REL-010`–`011`), OOD detection (`REL-014`), full `REL-002` prior-art contrast, and approved P2 longitudinal/dialogue studies remain open.
- Patient-level and site-level grouping metadata are unavailable in synthetic and MedMNIST NPZ fixtures; image-level bootstrap and seed SD are not population or clinical confidence intervals.
