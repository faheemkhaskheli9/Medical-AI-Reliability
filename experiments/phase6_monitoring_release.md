# Phase 6 — Drift monitoring replay (R07) and release regression gate (REL-017)

Backlog: REL-015, REL-016, REL-017, IN PROGRESS.

## Plan
1. **Time-window monitoring simulator (`monitoring.py`, R07):** replay 20 ordered windows (`window_size=120`, `shift_start=8`, `label_delay=3`) across 5 scenarios: `no_shift`, `benign_output_null` (unused feature shift), `abrupt_covariate`, `gradual_conditional`, and `abrupt_conditional`. Calibrate `input_ks`, `score_ks`, and `delayed_brier` alert thresholds strictly on 20 clean development windows (95th percentile), never tuning on replay. Attribute false alarms and true shift detections to the *observed* window (`t - label_delay` for `delayed_brier`).
2. **Candidate-model release gate (`release.py`, REL-017):** compare candidate models against a frozen calibrated baseline on locked clean/shifted slices under fixed tolerances (`GatePolicy`), returning `pass`, `fail`, or `inconclusive` (when slice `n < min_slice_n`) with `auto_deploy=False`. Verify against 5 planted candidates.

## Reproduce
```bash
rel run monitor --output runs/monitor-toy
rel run release --output runs/release-toy
```

## Measured synthetic pilot results (seed=19)
### R07 drift monitoring (`label_delay=3`)
| Scenario | Monitor | False-alarm rate | Alert burden | Detected | Delay (windows) | Missed high-Brier windows |
|---|---|---|---|---|---|---|
| `no_shift` | `input_ks` / `score_ks` / `delayed_brier` | 0.15 / 0.10 / 0.12 | 0.15 / 0.10 / 0.10 | False | — | 0 / 0 |
| `benign_output_null` | `input_ks` | **0.60** | **0.60** | False | — | 0 / 0 |
| `benign_output_null` | `score_ks` / `delayed_brier` | 0.10 / 0.12 | 0.10 / 0.10 | False | — | 0 / 0 |
| `abrupt_covariate` | `input_ks` / `score_ks` | 0.12 / 0.25 | 0.65 / 0.70 | True | 0 / 0 | 0 / 0 |
| `abrupt_conditional` | `input_ks` | 0.12 | 0.05 | **False** | — | **12 / 12** |
| `abrupt_conditional` | `delayed_brier` | 0.25 | 0.55 | **True** | **3** | 3 / 12 |
| `gradual_conditional` | `delayed_brier` | 0.25 | 0.50 | True | 4 | 3 / 11 |

### REL-017 release regression gate (5/5 matched expected verdicts, `auto_deploy=False`)
| Candidate | Expected | Actual | Clean AUROC (base → cand) | Clean Brier (base → cand) | Triggered checks |
|---|---|---|---|---|---|
| `candidate_equivalent` | `pass` | `pass` | 0.844 → 0.844 | 0.163 → 0.163 | — |
| `candidate_miscalibrated_same_auroc` | `fail` | `fail` | **0.844 → 0.844** | **0.163 → 0.193** | `clean:brier;clean:ece` |
| `candidate_shift_fragile` | `fail` | `fail` | 0.844 → 0.842 | 0.163 → 0.165 | `shifted:auroc;shifted:brier;shifted:ece` |
| `candidate_biased_threshold` | `fail` | `fail` | 0.844 → 0.844 | 0.163 → 0.232 | `clean:brier;clean:ece;clean:accepted_error;shifted:accepted_error` |
| `candidate_underpowered_slice` | `inconclusive` | `inconclusive` | 0.844 → 0.844 | 0.163 → 0.163 | `underpowered_slice:*` (`n=12 < 30`) |

## Verification and adversarial review
- Unit tests: 24 passed (`test_monitoring_release.py` verifies stream scenarios, delayed-label attribution, benign-vs-conditional drift separation, `pass`/`fail`/`inconclusive` gate logic, and CLI smoke runs).
- **Interpretation (H3 & H5):** `input_ks` false-alarms heavily on unused-feature shifts (`FAR=0.60`) and misses pure conditional shifts (`12/12` missed harmful windows), supporting H3. The release gate catches a calibration regression with identical AUROC (`0.844 → 0.844`) and flags underpowered slices as `inconclusive`, supporting H5.
- **Limitations:** synthetic tabular replay and planted regressions only; not clinical monitoring logs, longitudinal EHR data, or deployment certification.
