# Research protocol (draft)

## Study definition
Start with a fixed binary medical image classification task and explicitly distinguish simulated corruptions, observed cross-site shifts, label/prevalence shifts and conditional/concept shifts. No benchmark on one dataset constitutes patient safety evidence. Confirmatory questions: (1) how much predictive and calibration performance changes across shift, and (2) whether an uncertainty method improves held-out selective error at matched coverage versus raw confidence.

## Cohort and data handling
- Synthetic Gaussian mixtures or image generator: produce known covariate shift, prevalence shift and outcome-rule changes independently; document assumptions. Use for unit tests and monitoring truth.
- MedMNIST: choose one task before tuning, maintain published train/validation/test split; inspect source grouping metadata, report unknown grouping limitations. Fit transforms on train. Apply synthetic corruptions after splitting, with same case IDs/severity across methods.
- Camelyon17 WILDS: use official in-distribution and out-of-distribution splits; do not fit calibration on held-out site or inspect test labels during model selection. Site/slide grouping and patch-level label limitations must be documented. If compute forces subset use deterministic stratified selection from development only and specify test sample before training.
- Optional clinical structured study: define index encounter, time origin, endpoint and horizon, eligibility, missingness, censored cases, patient grouping and temporal split before querying MIMIC. Do not include post-outcome information, and obey credentialing and DUA.
- Obtain and version dataset license/access record, subset manifest, checksums, split groups and sample counts by class/site. Avoid PHI; no private data, patient IDs or restricted artifacts in git, telemetry, logs or external APIs.

## Main experiments
| ID | Study | Primary metric | Controls / complementary metrics |
|---|---|---|---|
| R01 | ERM baseline, small CNN and logistic baseline where appropriate | AUROC | AUPRC, confusion at fixed threshold and prevalence |
| R02 | Uncalibrated vs temperature/Platt scaling on development data | Brier score | NLL, ECE and calibration curves; evaluate ID and shifts |
| R03 | Corruptions: blur/noise/contrast/occlusion at 3 levels | Paired difference from clean AUROC | Brier, robustness curves; verify transformations preserve label plausibly |
| R04 | Fixed pretrained features / baseline ERM / domain-aware variant | OOD AUROC or locked benchmark metric | ID performance, compute, cross-site variation |
| R05 | Max confidence vs MC dropout vs deep ensemble | Risk at 80% coverage (predefined research target) | Coverage-risk curve, AURC, actual realized coverage, group abstention |
| R06 | Confidence, energy/entropy and embedding-based OOD | OOD detection AUROC | OOD prevalence, AUPRC, false positive rate at preselected recall |
| R07 | Replay with abrupt, gradual and no drift | False alarms and detection delay | Input drift/change-point score, label latency, window counts; blind test windows |
| R08 | Release regression harness | Detection of planted regressions | False blocks, fixed test cases, change in subgroup error, calibration, runtime |
| R09 | Optional independent synthetic dialogue safety tests | Exact constraint violation rate | Task completion, groundedness with curated cases, ambiguity and refusal correctness; expert review of rubric |

Protocol decisions: partition training, validation, internal test, external/site test as evidence permits. Freeze test configuration before selecting models, thresholds and metrics. Use at least three training seeds where feasible and matched evaluation cases, acknowledge limited generalization. Temperature scaling on validation only; compare no-calibration baseline. Predeclare error/tolerance definitions; any thresholds are research engineering thresholds, not clinical standards.

## Metrics and statistical analysis
- AUROC and AUPRC with binary label orientation and positive prevalence. At threshold selected only on validation, report counts TP/FP/TN/FN, recall, specificity, PPV and NPV; note cost/benefit not assessed.
- Brier, NLL with documented clipping, ECE with binning strategy plus curve and sample counts. Compare ECE sensitivity to bin count.
- Selective prediction: risk conditional on accepted samples, coverage = accepted/total eligible; plot risk vs realized coverage. Distinguish fixed score threshold transported from validation versus retrospective comparison at matched coverage, report both. Do not present abstention as universally beneficial; quantify rejection among groups.
- OOD labels are defined externally (site or specified corruption), not inferred from whether classifier is wrong. Orient detector scores consistently. Establish method threshold on validation or independent development/OOD surrogate only.
- Monitoring: simulate ordered windows, inject known shifts and no-shift cases; compare per-feature KS/PSI where appropriate, embedding distance (e.g. MMD), probability distribution and outcome metrics when delayed labels arrive. Fit threshold to false-alert target on no-drift development windows, evaluate holdout; report window size, detection delay units, false alarm rate and alarm fatigue. Drift is not equivalent to model degradation.
- Bootstrap groups (patient/slide, not correlated patches) when available; paired differences on fixed cases; 95% intervals. Report effective sample size, seeds and failures; stratify only where metadata and group counts permit. If subgroup small, mark unreliable or suppress per access rules.
- Before full experiments specify primary endpoint, sample-size feasibility and multiplicity strategy. Report exploratory tests distinctly.

## Contracts and reproducibility
Model outputs: sample key, label (evaluation only), logits/probabilities, optional uncertainty, prediction threshold version, group/site metadata, timestamps (synthetic or authorized). Shift manifest specifies transformation type/parameters, input source hash, seed and case IDs. Run metadata includes model/version, code SHA, config, data/split hash, calibration artifact, hardware, seeds, resource usage and completion status. CI must run synthetic fixtures and metrics tests without GPU/network. Verify that inference pipeline does not see test labels or future observations. Produce failure taxonomy and report invalid runs.

## Release gate design
Set absolute and allowed degradation limits using development experiments, not fabricated clinical guarantees. Gating report can output pass/fail/inconclusive; inconclusive groups or missing labels are visible. Compare candidate against same frozen baseline, run known regression fixtures and audit feature/preprocessing and model version changes. Include model-card scope, prohibited clinical use, rollback simulation, human review and residual risk. No automatic deployment.

## Sources
- MedMNIST: https://medmnist.com/v2 ; https://github.com/MedMNIST/MedMNIST
- WILDS datasets (Camelyon17 site-shift design): https://wilds.stanford.edu/datasets/
- MIMIC access: https://mimic.mit.edu/docs/faq/how-to-get-access.html ; https://physionet.org/content/mimic-iv-ed/2.2/
- Metrics Reloaded: https://www.nature.com/articles/s41592-023-02151-z
- CLAIM reporting guidance: https://github.com/RSNA/claim
Review original temperature scaling, MC dropout, deep ensemble, selective prediction, OOD and drift detection papers before implementation; record bibliographic evidence, reproduction settings and limitations. An adversarial literature review should determine whether the final contribution exceeds established benchmarks.
