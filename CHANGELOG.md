# Changelog

All notable changes to `medical-ai-reliability` are documented in this file.
This repository is research software only and is not validated for clinical care.

## [0.7.0] - 2027-01-02

### Added
- Subgroup calibration & minority-slice governance benchmark (`rel run subgroup`, `src/medical_reliability/subgroup_audit.py`) evaluating global vs. per-subgroup temperature calibration across majority, shifted-minority, and underpowered (`inconclusive`) slices with explicit worst-subgroup Brier/ECE/FPR/FNR gaps (#17).

## [0.6.0] - 2027-01-02

### Added
- Split-conformal set coverage pitfalls benchmark (`rel run conformal`, `src/medical_reliability/conformal.py`) evaluating LAC conformal prediction sets across repeated calibration splits and 5 shift regimes, separating marginal coverage, class-conditional coverage gaps, and set cardinality (#15).

## [0.5.0] - 2027-01-02

### Added
- Synthetic clinical dialogue reliability fixtures and deterministic rule-based verifier (`rel run dialogue`, `REL-021`–`022`) separating grounding, policy/allergy, clarification, red-flag escalation, and over-refusal failures across 4 candidate responders (#13).

## [0.4.0] - 2027-01-02

### Added
- Label-free performance estimation comparators (`ATCEstimator` and `DoCEstimator`) in `rel run monitor` with `est_error_mae` evaluated alongside `input_ks`, `score_ks`, and `delayed_brier` (#11).
- Multi-site shift adapter (WILDS Camelyon17 schema enforcing hospital-site and slide-level disjointness) and ERM vs. exponentiated-gradient Group DRO harness (`rel run site`, `R04`, `REL-010`–`011`) with slide-cluster bootstrap ΔBrier (#10).
- Full-method prior-art contrast table (`REL-002` closed for the synthetic/local suite) in `LITERATURE_REVIEW.md` and updated `BENCHMARK_CARD.md` (#9).

## [0.3.0] - 2027-01-02

### Added
- Zero-dependency offline HTML research viewer (`rel view`) with non-clinical banner, provenance, limitations, condition/method filters, and failure-only inspection (#7).
- `R06` OOD vs. error detection baselines (`rel run ood`: `neg_confidence`, `predictive_entropy`, `neg_energy`, train-fitted penultimate `mahalanobis`) plus `PlattScaler` and `IsotonicCalibrator` (`REL-014`) (#6).
- `R07` delayed-label drift monitoring replay (`rel run monitor`, `REL-015`–`016`) and candidate release regression gate (`rel run release`, `REL-017`) (#3).
- Verified local MedMNIST-C zip archive adapter, uncertainty adapters (`SingleModelAdapter`, `MCDropoutAdapter`, `TinyCNNEnsemble`), and `R05` matched-coverage selective evaluation (`rel run selective`) (#2).
- `BENCHMARK_CARD.md` (`REL-018`) summarizing benchmark suite, failure modes, and limitations (#4).
- Verified local `--dataset` support in `rel run repeat` (#1).
- MIT License (#5).
- Wheel build and installed-CLI verification step in GitHub Actions CI.

## [0.2.0] - 2026-04-01

### Added
- Pinned public dataset acquisition and SHA-256 verification (`rel data acquire` / `verify`).
- Fixed-data multi-seed repeatability evaluation (`rel run repeat`).
- Paired image corruption and calibration evaluation (`rel run image`).

## [0.1.0] - 2026-03-01

### Added
- Initial synthetic shift calibration and reliability benchmark (`rel run synthetic`).
- Research governance documents (`RESEARCH_PLAN.md`, `LITERATURE_REVIEW.md`, `IMPLEMENTATION_BLUEPRINT.md`, `BACKLOG.md`).
