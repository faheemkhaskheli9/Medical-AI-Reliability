# Medical AI Reliability

**Status:** Basic CPU synthetic reliability pilot implemented and executed; medical-image and external-site validation pending.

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

Local source tests, wheel build and installed CLI reproduction passed on Python 3.12; Ruff and hosted CI are configured but were not executed locally. Synthetic pilot only, not patient care or a claim of research novelty. The [backlog](BACKLOG.md) tracks incomplete scope.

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
