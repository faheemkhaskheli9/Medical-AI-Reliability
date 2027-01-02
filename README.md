# Medical AI Reliability

**Status:** Version 0.7.0: synthetic shift, selective prediction, multi-site ERM vs. Group DRO (`R04`), OOD vs. error detection (`R06`), delayed-label + ATC/DoC drift monitoring (`R07`), split-conformal coverage pitfalls, subgroup calibration & minority-slice governance, release-gate, synthetic clinical dialogue reliability (`REL-021/022`), prior-art contrast (`REL-002`), and offline viewer implemented; real medical image and external-site validation remain pending.

## Quickstart: implemented synthetic pilot (v0.1.0)

Controlled no-shift, covariate, prior, conditional and output-null shifts; logistic baseline and validation-only temperature scaling; AUROC/AUPRC, confusion, Brier/NLL/ECE, reliability bins, tie-aware risk-coverage/AURC and validation-fixed abstention. The raw logits are intentionally over-scaled to exercise calibration.

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -c requirements-lock.txt -e .
python -m unittest discover -s tests -v
rel run synthetic --profile toy --config configs/synthetic_toy.json --output runs/rel-toy
```

The output directory must be new; choose another path for repeat runs. It contains a run manifest, case-level CSV and metric summary. See [measured synthetic example](examples/pilot/README.md), [metrics](examples/pilot/metrics.csv) and [provenance](examples/pilot/run.json). Seven synthetic shift conditions, raw and calibrated results (14 aggregate and 4,200 prediction rows). Clean synthetic AUROC 0.844; Brier 0.169 raw versus 0.163 calibrated. Output-null prediction metrics are identical. This is a controlled simulation with intentionally scaled logits.

Local source tests, wheel build and installed CLI reproduction passed on Python 3.12; Ruff was unavailable locally; the v0.1.0 hosted CI completed successfully. Synthetic pilot only, not patient care or a claim of research novelty. The [backlog](BACKLOG.md) tracks incomplete scope.

## Phase 2: image-based reliability

```bash
python -m pip install -c requirements-lock.txt -e .
rel run image --profile toy --output runs/image-reliability
```
Trains a small NumPy CNN on synthetic images using the same deterministic data/model contract as Explainable-Medical-AI. Validation-only temperature calibration and confidence thresholds are frozen before test. Compares clean images with 3 severity levels each of noise, blur and contrast (custom distortions, **not a MedMNIST-C reproduction**). Reports discrimination, calibration, fixed decision thresholds, selective prediction, risk-coverage, and paired image-level bootstrap intervals for Brier-score change. [Measured toy outputs](examples/phase2/metrics.csv) include 20 aggregate rows and 1,600 prediction records. The deliberately easy shape classification task yields high clean accuracy; at severe contrast degradation all samples can be accepted despite 50% error. This illustrates why calibration/abstention must be tested under shift, not a clinical result. Bootstrap intervals are image-level and do not account for unavailable patient groups.

### Optional verified local dataset

Use the [official MedMNIST source](https://github.com/MedMNIST/MedMNIST) and [official release](https://doi.org/10.5281/zenodo.10519652) after checking subset terms and original source. A binary grayscale 28×28 subset such as PneumoniaMNIST can be evaluated locally without new dependencies. Verify file provenance and compute SHA256 before running.
```bash
rel run image --profile toy --dataset data/pneumoniamnist.npz --sha256 YOUR_VERIFIED_SHA256 --confirm-data-terms --output runs/local-image
```
The verified local loader checks format, binary labels, digests and exact cross-split duplicates. Patient-level group boundaries are not established by these checks. It has been exercised using a synthetic NPZ fixture, not actual medical data. No images or model checkpoints are committed; calibrator, risk-coverage tables and checkpoints are local run artifacts. Existing [MedMNIST-C code](https://github.com/francescodisalvo05/medmnistc-api) needs its own version, terms, and definition audit before claiming benchmark compatibility.


## Mission
Build a research testbed for measuring and managing failures of medical AI as data, populations, acquisition or model versions change. Study discrimination, calibration, uncertainty, out-of-distribution detection, selective prediction, drift monitoring and reproducible release evaluation. The primary deliverable is a transparent reliability benchmark with measured limitations rather than a claim that a model is safe.

## Research objectives
1. Establish reproducible in-distribution performance and calibration baselines and quantify degradation under specified shifts.
2. Compare uncertainty estimates and abstention policies at matched coverage, including areas with scarce labels.
3. Separate distribution-shift detection from detecting individual model errors; quantify false alerts, delays and when degradation occurs without a useful alert.
4. Evaluate safeguards and model-release checks through simulated monitoring, delayed labels, and regression testing.
5. Characterize subgroup and site performance with meaningful sample sizes and uncertainty; avoid generalizing beyond observable metadata.
6. Extend validated methods to a separately defined synthetic clinical dialogue benchmark, without mixing imaging and conversational outcomes.

## Hypotheses (to evaluate)
- H1: calibration learned from development data degrades on some held-out sites or corruption severities.
- H2: ensembles and uncertainty-based rejection reduce error at some fixed coverage levels compared with confidence-only rejection; benefits may disappear under shift.
- H3: input-feature drift scores alone are insufficient to identify all accuracy or calibration failures.
- H4: domain-aware training or alignment may trade in-distribution performance for robustness; compare against a strong ERM baseline.
- H5: gated release tests detect regressions that aggregate AUROC obscures.

## Research scope
V0: image classification, small public benchmark, controlled corruptions and data integrity tests. V1: multi-site pathology benchmark with untouched out-of-domain split. V2: monitoring simulation, uncertainty and selective prediction, subgroup reporting and model-release regression suite. V3: optional authorized longitudinal clinical data and independently constructed simulated clinical conversations. Human or prospective clinical studies require separate governance and expertise. No deployment to real patient workflows.

## Data strategy
| Source | Purpose | Caveat |
|---|---|---|
| Synthetic labelled datasets | Unit tests with known covariate, prior and conditional shift; delayed labels | Simulated, not evidence of clinical safety |
| MedMNIST (e.g. PneumoniaMNIST) | Low-compute prototype using documented splits | Artificial corruptions do not establish external validation; verify patient grouping where available |
| WILDS Camelyon17 | Histopathology patch classification with site domains | Respect official split; report patch-level limitations and cluster uncertainty by slide if IDs permit |
| MIMIC-IV-ED (optional) | Structured prediction, temporal drift and monitoring | Obtain credentialing and accept data-use terms; specify endpoint/index time and availability before access |
| Synthetic dialogue fixtures (later) | Test workflow constraints and factual response consistency | No real patient prompts or real medication recommendations; expert review of scoring rubrics |

Data remains local or in approved storage, with no private records in git, external LLM APIs or public logs. Review licensing of images, weights and derived artifacts independently.

## Planned system
```
data manifest -> split + integrity checks -> baseline training
 -> calibration on validation data -> frozen prediction interface
 -> shift generator / domain replay -> metrics + uncertainty + OOD detectors
 -> time-window monitor + simulated alert policy -> report + regression suite
```
Modules: `datasets`, `models`, `calibration`, `uncertainty`, `shifts`, `metrics`, `monitoring`, `release`, `reporting`; model adapter returns logits/probabilities, metadata and optional uncertainty. Shift experiments carry type, severity and deterministic seed. Monitoring models and thresholds are fit on development windows and evaluated on held-out replay, never tuned on the final test outcomes.

Candidate stack: Python, numpy/pandas/scipy, scikit-learn, PyTorch, torchvision, WILDS, medmnist, matplotlib and pytest. Start with lightweight models, optional GPU, configurable data sizes; keep environment lock and hardware/resource logs.

## Measurement dimensions
- Predictive: AUROC, average precision/AUPRC with prevalence, sensitivity/specificity and confusion matrix at a preselected validation threshold.
- Calibration: Brier score, negative log-likelihood, ECE with bins stated and reliability curves.
- Uncertainty/selective prediction: risk-coverage and area under risk-coverage curve; fixed coverage/abstention comparisons, with sample sizes.
- OOD versus ID: AUROC/AUPRC and false positive rate at target sensitivity; clearly define score orientation and which distribution is positive.
- Drift monitoring: false alarms, detection delay, sensitivity, alert burden, label availability and cost assumptions.
- Group/site: sample and class counts, absolute metric values, confidence intervals and gaps; no unsupported fairness certification.
- Resource: runtime, memory and energy only if measured; descriptor for hardware and batch size.

## Release acceptance
A synthetic test run and low-compute image benchmark must complete; frozen split and test leakage checks must pass; baseline calibration and shifted evaluation artifacts must be regenerated from configuration. Report at least three severity levels, at least three seeds for training-dependent comparisons when feasible, uncertainty intervals, negative results and failure slices. No real-world clinical deployment, regulatory compliance or safety certification is implied.

Read [research protocol](RESEARCH_PROTOCOL.md) for experiment detail, data and sources; [backlog](BACKLOG.md) is the implementation order.

### Fixed-data repeatability study

Run `rel run repeat --output runs/repeat` for three training seeds and fixed synthetic data, or pass `--dataset ... --sha256 ... --confirm-data-terms` to repeat on a verified local binary NPZ dataset. See [phase 3 plan](experiments/phase3.md) and [measured results](examples/phase3/README.md). Seed SD is descriptive, not a patient-level confidence interval.

### Public dataset acquisition

See [Phase 4 dataset workflow](experiments/phase4.md) for official sources, checksums, commands and limitations.

### Uncertainty adapters and MedMNIST-C selective prediction (R05)

Run `rel run selective --output runs/selective-toy` to compare single-model confidence/entropy, deterministic test-time MC dropout, and a 5-member ensemble under both validation-locked thresholds and tie-aware matched coverage. To evaluate an official verified local MedMNIST-C archive (without mixing custom corruptions), pass `--dataset`, `--sha256`, `--confirm-data-terms`, `--medmnistc`, and `--medmnistc-sha256`. See [Phase 5 plan and measured toy results](experiments/phase5_selective.md).

### Drift monitoring replay (R07) and release regression gate (REL-017)

Run `rel run monitor --output runs/monitor-toy` for time-window drift monitoring with delayed labels (clean-dev-calibrated input KS, output score KS, and delayed Brier monitors), and `rel run release --output runs/release-toy` for the planted-regression candidate release gate (`pass` / `fail` / `inconclusive`, no auto-deployment). See [Phase 6 plan and measured results](experiments/phase6_monitoring_release.md) and [BENCHMARK_CARD.md](BENCHMARK_CARD.md).

### OOD vs. error detection (R06, REL-014) and calibrator comparison

Run `rel run ood --output runs/ood-toy` (or pass `--dataset ... --sha256 ... --confirm-data-terms`) to compare `neg_confidence`, `predictive_entropy`, `neg_energy`, and penultimate-feature `mahalanobis` separately on OOD detection and individual error detection, alongside `raw`, `temperature`, `platt`, and `isotonic` calibration under shift. See [Phase 7 plan and measured results](experiments/phase7_ood_calibration.md).

### Multi-site shift (R04, REL-010–011)

Run `rel run site --output runs/site-toy` (or pass a verified local Camelyon17-schema NPZ with `--dataset ... --sha256 ... --confirm-data-terms`) to enforce hospital-site and slide-level split disjointness and compare ERM vs. exponentiated-gradient Group DRO (raw and `id_val`-calibrated) with slide-grouped bootstrap Brier deltas and worst-site error.

### Offline research viewer

Generate a self-contained HTML viewer from completed runs:
```bash
rel view --runs runs/monitor-toy runs/release-toy runs/ood-toy runs/site-toy --output runs/viewer.html
```

## License

[MIT](LICENSE)
