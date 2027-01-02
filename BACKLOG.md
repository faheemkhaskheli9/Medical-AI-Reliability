# Ordered implementation backlog

## Execution policy
Tasks below are OPEN unless explicitly tracked in the implementation status; this is the authoritative backlog. Work in dependency order, pick the earliest unblocked priority, and update task status with commit, tests, actual artifacts and unresolved limitations. One logical change per commit; run relevant tests, lint and smoke run before committing. Do not mark experiments complete before real execution and inspection. Record literature/source links and adversarial review in an experiment note before implementing each method. Do not regenerate the backlog instead of implementing open work. Reassess scope after actual pilot data, resource measurements and research review.

Statuses: OPEN / IN PROGRESS / BLOCKED / DONE. P0 = foundation/MVP; P1 = core research; P2 = expansion conditional on evidence/access. All acceptance criteria are engineering/research targets, not clinical standards. Every experiment must have versioned configuration, data provenance, fixed splits, actual results, code commit, reproduced commands and limitations. Negative results count; fabricated values never count.

## Implementation status — basic code (2026-12-29)

REL-001, REL-003–005, REL-007 and REL-009: IN PROGRESS (synthetic pilot, five tests, wheel and installed CLI verified). REL-002, REL-006 and REL-008 remain OPEN. MedMNIST/MedMNIST-C rights, grouping, image benchmark, real site shift, repeated-seed confidence intervals, delayed-label monitoring and full M0 remain pending.

**Actual verification:** `python -m unittest discover -s tests -v`, source compilation, offline wheel build, wheel installation without fetching dependencies, and installed CLI rerun with byte-identical aggregate metrics passed. The [example report](examples/pilot/run.json) records actual configuration/source/input hashes and limitations. Ruff was unavailable locally; v0.1.0 hosted CI subsequently completed successfully. No clinical data used. Seven synthetic shift conditions, raw and calibrated results (14 aggregate and 4,200 prediction rows). Clean synthetic AUROC 0.844; Brier 0.169 raw versus 0.163 calibrated. Output-null prediction metrics are identical. This is a controlled simulation with intentionally scaled logits.

Next: finish incomplete foundation acceptance criteria and full method/rights review before expanding. Do not mark M0 complete from this smoke pilot.

## Implementation status — phase 2 (v0.2.0)

REL-006–009 and REL-012–013: IN PROGRESS with trainable lightweight image model, verified binary NPZ local adapter, validation-only temperature calibration, fixed confidence thresholds, paired clean/3×severity distortion panel, tie-aware risk-coverage and paired image-level bootstrap Brier delta. REL-004/005 prior synthetic metrics remain byte-identical. Local tests 10/10, wheel and local NPZ fixture path passed. Actual public MedMNIST-C data and method definitions not reproduced; custom perturbations are explicitly labeled. REL-002, REL-010/011, REL-014–018 and actual multicenter/monitoring study remain OPEN.

**Measured phase-2 evidence:** 20 aggregate, 1,600 case-condition predictions on 80 toy test images; clean synthetic AUROC 1.0, severe contrast condition accepted all and misclassified half under the locked confidence rule, for both raw and calibrated scores. [Metrics](examples/phase2/metrics.csv), [calibration](examples/phase2/calibration.json), [provenance](examples/phase2/run.json). Model parameter digest matches XAI toy run. This is a controlled demonstration, not performance on medical images. Next: audit official dataset and MedMNIST-C definitions and grouping, run real image benchmark with repeated seeds and paired uncertainty, then site shift and delayed-label reliability. M0/M1 incomplete.


## Implementation status — phase 3 (2026-12-29)

REL-006–009, REL-012–013: IN PROGRESS. Three fixed-data training-seed repetitions implemented and executed. Fixed input hashes verified; condition-matched contrasts, per-seed metrics, descriptive mean/sample SD/range/valid counts, child manifests and regression tests available. [Plan and adversarial review](experiments/phase3.md); [actual results](examples/phase3/README.md). 60 seed-level and 180 descriptive/contrast metric rows; under severe contrast degradation, calibration still accepted 100% with 50% accepted-error across all three seeds. Calibration is not a shift safety guarantee.

Local tests: 12 passed. Hosted CI repeat smoke configured; remote status pending. Next: audit dataset terms/grouping and official MedMNIST-C corruptions; add delayed-label monitoring and independent site/task-null controls. M0/M1 remain incomplete.

## Implementation status — phase 4 acquisition (2026-12-30)

REL-006–009: IN PROGRESS. Pinned public dataset acquisition, checksum gate, local verification/import and offline fixture tests implemented. [Plan, sources, commands and limitations](experiments/phase4.md). Tests: 14 passed. Real downloads/training not completed; patient-level grouping and clinical validation remain open. Next: acquire verified real files and execute held-out baseline, then advance model/benchmark methods after inspection.

## Implementation status — phase 5 uncertainty & MedMNIST-C adapter (2026-12-31)

REL-012, REL-013, and MedMNIST-C archive adapter: IN PROGRESS. Implemented `medmnistc.py` (verified local Zenodo zip adapter with 5-severity parsing, label alignment, traversal protection, and exact area-average downsampling), `uncertainty.py` (single-model, deterministic feature MC dropout, and deep ensemble adapters with entropy/MI/std decomposition), score-based tie-aware matched-coverage and group abstention metrics in `metrics.py`, and `rel run selective` (`selective_experiment.py`). Tests: 21 passed; ruff clean. [Plan, commands and measured toy results](experiments/phase5_selective.md). On the synthetic toy benchmark, MC dropout (`neg_member_std`) improves matched-80% error under severe noise (`0.203` vs `0.250`), while neither MC dropout nor a 5-member ensemble fixes the contrast-shift collapse and per-member temperature scaling saturates shifted scores into ties. Real MedMNIST-C archive execution, WILDS Camelyon17 (REL-010/011), OOD (REL-014), and monitoring (REL-015–017) remain OPEN.

## Implementation status — phase 6 monitoring replay & release gate (2026-12-31)

REL-015, REL-016, REL-017, and REL-018: IN PROGRESS. Implemented `monitoring.py` (`rel run monitor`: 20-window replay across `no_shift`, `benign_output_null`, `abrupt_covariate`, `gradual_conditional`, and `abrupt_conditional` with clean-dev-calibrated `input_ks`, `score_ks`, and `delayed_brier` monitors), `release.py` (`rel run release`: fixed-tolerance release gate returning `pass`/`fail`/`inconclusive` with `auto_deploy=False` and 5 planted candidates), and `BENCHMARK_CARD.md` (REL-018). Tests: 24 passed; ruff clean. [Plan, commands and measured synthetic results](experiments/phase6_monitoring_release.md). Supports H3 (`input_ks` yields 0.60 FAR on unused-feature shift and misses 12/12 high-Brier windows under abrupt conditional shift, whereas `delayed_brier` catches it at `delay=3`) and H5 (release gate fails a miscalibrated candidate with identical AUROC `0.844` and marks an `n=12` slice `inconclusive`). Real MedMNIST-C execution, WILDS Camelyon17 (REL-010/011), OOD (REL-014), and REL-002 remain OPEN.

## Implementation status — phase 7 R06 OOD vs. error detection & calibrators (2027-01-02)

REL-014: IN PROGRESS. Implemented `ood.py` (`rel run ood`: `neg_confidence`, `predictive_entropy`, `neg_energy`, and train-fitted penultimate-feature `mahalanobis` evaluated separately on OOD detection vs. individual error detection with AUROC, AUPRC, and exact tie-aware FPR@95%TPR) and added `PlattScaler` and `IsotonicCalibrator` to `calibration.py`. Tests: 27 passed; ruff clean. [Plan and measured results](experiments/phase7_ood_calibration.md). On the synthetic benchmark, penultimate `mahalanobis` detects every shift and far-OOD condition cleanly (`AUROC=1.000, FPR95=0.000`) where logit-based detectors fail (`AUROC 0.000–0.250`), while separately showing OOD detection ≠ error detection (`blur_3` has 0 errors; `contrast_3` error AUROC is `0.667`). Real MedMNIST-C execution, WILDS Camelyon17 (REL-010/011), and REL-002 remain OPEN.

## Implementation status — phase 8 viewer, v0.3.0 release & REL-002 prior-art gate (2027-01-02)

REL-002: DONE for the `v0.3.0` synthetic/local suite (external-site and label-free comparator cross-checks remain conditional). Added zero-dependency offline HTML research viewer (`rel view`, `viewer.py`, 29 tests passing), published [CHANGELOG.md](CHANGELOG.md) and `v0.3.0` release with CI wheel-build + installed-CLI verification, added the full-method prior-art contrast table to [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md), and updated [BENCHMARK_CARD.md](BENCHMARK_CARD.md) to `v0.3.0`. Real MedMNIST-C archive execution (`--local-file`), WILDS Camelyon17 multi-site shift (`REL-010`–`011`), and approved P2 clinical/dialogue studies remain OPEN.

## Active implementation cycle — 2026-12-29

**Focus:** R01–R03, a reproducible clean/shifted calibration pilot; this is the third two-week block (weeks 5–6) of a six-week portfolio cycle across the three medical research repositories, approximately 40 focused hours (4 hours/day, 5 days/week). Estimates are conditional on public data access and local compute. Task statuses are tracked below; no experiment is complete until verified.

| Working block | Existing tasks | Concrete output and acceptance check |
|---|---|---|
| 1 (6 h) | REL-001,003 | Installable package, typed config/CLI, dependency lock, pytest/ruff CI and offline synthetic smoke run. Implement source/terms/group/label manifest and split-integrity tests; reject duplicates, track missing grouping. |
| 2 (8 h) | REL-002 | Evidence table of at least 10 relevant original studies on calibration, selective prediction, corruption/site shift, OOD and drift. Verify original papers and official dataset terms; record differences between error detection, shift detection and clinical validation. Identify a bounded hypothesis and counterexamples before implementing methods. |
| 3 (8 h) | REL-004,005 | Deterministic synthetic covariate, prior and conditional shifts with known labels; implement discrimination, calibration and risk-coverage metrics. Verify hand-computable fixtures, score orientation, class-degenerate behavior and no division by zero; flag invalid results. |
| 4 (10 h) | REL-006,007 | Lock one feasible binary MedMNIST task (candidate PneumoniaMNIST; confirm terms and split metadata before selection). Train small CPU/GPU-optional baseline, fit calibration on validation only, select fixed threshold and serialize provenance. Use development data for any model choices. |
| 5 (8 h) | REL-008,009 | Apply at least three predeclared corruption severity levels to matched held-out cases, with clean control and plausibility review. Compare clean/shift metrics and raw/calibrated results; generate paired estimates, uncertainty intervals, reliability plots and representative errors. |

**Literature-driven refinement (2026-12-29):** See the [evidence matrix and prior-art review](LITERATURE_REVIEW.md). REL-002 has a preliminary 14-study evidence matrix but remains OPEN pending full-method/rights verification and novelty contrast. REL-004/008 should include no-shift, output-null and harmful synthetic controls; audit and reuse MedMNIST-C corruption definitions/splits where compatible rather than creating a duplicate benchmark. REL-005/007/009 must report discrimination, calibration and locked-threshold outcomes separately. REL-015–017 should compare detection, task relevance and metric-specific harm under delayed labels, including false-alert burden and missed accepted-set error/calibration harm. Do not claim generic corruption, calibration, OOD or drift monitoring as novel; contrast MedMNIST-C, recent shift identification and construct-valid monitor evaluation in detail.

**First executable result:** a single CPU-friendly synthetic command plus a small public-image pilot (proposed `rel run synthetic --profile toy` and `rel run benchmark --profile pilot`) produces versioned case predictions, corruption manifest, calibration artifact, metric tables and plots. R01 AUROC/AUPRC and fixed-threshold confusion, R02 Brier/NLL plus reliability curve, R03 paired degradation from clean conditions. Compare without recalibrating on test data; target at least three training seeds if feasible, preserve actual seed counts and note missing grouping metadata. Report all failed/inconclusive runs. Do not describe artificial corruption as site/clinical validation.

**Gate to the following cycle:** REL-001–009 and actual R01–R03 evidence, or explicitly scoped exploratory synthetic result if data/compute blocks public-image run (M0 remains incomplete in that case). Next prioritize REL-010/011 and REL-012/013, using untouched site splits, comparable baselines and fixed-versus-matched-coverage analyses. Defer dashboards, live alerting and clinical conversations. Coordinate the future image benchmark with Explainable-Medical-AI only if dataset/task/terms permit; use matched case IDs, compatible model output contracts and separate evaluation hypotheses. Never expose private prompt or clinical data.

**Adversarial review:** aggregate AUROC can hide calibration failures and subgroup differences; report prevalence, denominators and uncertainty, and mark unsupported slices inconclusive. Corruptions may change label meaning or test an unrealistic shift; record transformation plausibility and separate synthetic evidence from observed domain shift. Better calibration on development data can worsen under shift; compare raw and calibrated on locked test cases. Test-set threshold tuning, patch/patient correlation and missing grouping metadata can invalidate inference; log these as explicit limitations and stop stronger conclusions when necessary.


## Implementation blueprint — first 90 days

This expands the active cycle within the existing backlog. Portfolio sequencing: QMI weeks 1–2 and 7–8, XAI weeks 3–4 and 9–10, REL weeks 5–6 and 11–12. Budget 20 h/week total, approximately 80 h per repo; unresolved gates precede calendar dates. Each first release is independent, not a clinical deployment.

### Phase A: reproducible calibration and shift benchmark (weeks 5–6, REL-001–009)
| Checkpoint | Build and verify |
|---|---|
| A1 | Installable package, offline CLI/CI, `src/rel/datasets.py`, `models.py`, `shifts.py`, `metrics.py`, `calibration.py`, `evaluation.py`, `reporting.py`, `cli.py` (split modules if warranted), `tests/`, `configs/r01_r03_pilot.yaml`, dependency lock, source/terms/group/split manifest, ignored data/artifacts. |
| A2 | Implement known synthetic no-shift, covariate, prevalence and conditional shifts; explicit output-null and output-relevant controls with independently verified frozen-function behavior. Test seeded reproducibility, split integrity and known-label shifts. |
| A3 | Implement hand-checkable AUROC/AUPRC, confusion, Brier/NLL and ECE bins, risk-coverage; test score orientation, prevalence, ties, zero/empty/one-class groups, flags and fixed-threshold logic. Compare reference library values where appropriate. |
| A4 | Audit MedMNIST/MedMNIST-C terms, supported task/resolution, grouping and official splits. Select one feasible binary task before training, implement small baseline and validation-only calibrator; lock threshold and save model/checkpoint/preprocess hashes. Use a common XAI dataset only if it matches scope. |
| A5 | Execute R01–R03: clean and at least 3 declared corruption severities on matched held-out cases; reuse established MedMNIST-C definitions where appropriate, record raw/calibrated and fixed-threshold differences, paired uncertainty, failure cases and actual seed count. Save manifest, metric table and reliability curves. Complete focused full-method comparison against MedMNIST-C, 2026 construct-valid monitoring and 2025 shift identification work. |

**Release A gate:** `rel run synthetic --profile toy` and `rel run benchmark --profile pilot` reproducible with real inspected artifacts, relevant tests and no test-label fitting. If data/compute prevents R01–R03, release synthetic result clearly as partial; M0 remains incomplete.

### Phase B: site shift and selective prediction (weeks 11–12, REL-010–014)
| Checkpoint | Build and verify |
|---|---|
| B1 | Audit WILDS Camelyon17 site/slide roles, license and compute, freeze official ID/OOD evaluation. Train or use documented strong ERM baseline with fixed limited development profile (REL-010); record patch-level limitations. If site access/compute blocks tasks, log blocker and continue independent REL-012–013 where dependencies completed. |
| B2 | REL-011: compare one literature-justified domain robustness variant with matched baseline only if B1 complete and time/resources permit. No cross-site test adaptation or post-hoc selection. |
| B3 | REL-012–013: implement confidence/entropy, MC dropout or low-cost ensemble adapters as feasible; verify deterministic fixtures, score orientation, uncertainty contract and actual coverage. Compare fixed validation threshold with retrospective matched-coverage risk (primary target predefined), AURC, group rejection, compute and uncertainty intervals. |
| B4 | REL-014: confidence and embedding/energy OOD score benchmark if independent site/OOD roles available; report detection AUROC, AUPRC, false positive rates at predeclared target, and distinguish OOD from individual prediction error. Export R04–R06 where actually executed, with configs, manifests, per-case authorized aggregates and failure notes. |

**Release B gate:** real site and uncertainty experiments with dependencies verified; no claim of M1 completion when any required task is blocked or incomplete. After 90 days: REL-015–018 (sequential replay with null/harmful/benign shifts, delayed labels, false alerts/delay/missed harm, regression gate with pass/fail/inconclusive), then only approved P2 expansions for clinical data and separate synthetic dialogue reliability.

### Engineering and evidence contract
- The synthetic pilot command is implemented; additional planned commands are not. CI: `ruff check .`, `pytest -q`, offline synthetic smoke. Pin dependency versions after install; avoid unnecessary model families, GPUs, dashboards and external LLMs.
- Each `runs/<run_id>/` includes `run.json` (commit/config/data/split/model/calibration versions, seeds, hardware, duration, status), `metrics.csv`, `cases.csv` (synthetic or permitted keys), shift manifest, reliability plots and invalid/failure log; publish only safe aggregates and reproduction steps. Add `experiments/R01_R03.md` and `experiments/R04_R06.md` with claim, prior-art contrast, actual outcomes and limitations.
- Stop on split/mislabeled cohort or calibration leakage; never convert synthetic corruption into claims of clinical safety. If group metadata missing, make uncertainty/limits explicit. On 16 GB RAM/6 GB VRAM, use small models, capped patch count and measured resource budget; no unplanned infrastructure cost.


## P0 — reliability benchmark MVP
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| REL-001 | Python project, typed configs, CLI, dependencies, CI | — | Format/lint/tests and CPU smoke run pass from clean checkout; excluded secrets/data/artifacts |
| REL-002 | Structured literature review | — | At least 10 original studies on calibration, selective prediction, domain shift, OOD and drift; gaps and adversarial review recorded |
| REL-003 | Registry and split validation | REL-001 | Source/terms/hash and groups/labels tracked; train/test overlaps fail tests; missing metadata explicitly reported |
| REL-004 | Synthetic shift generator | REL-001 | Known covariate/prior/conditional shifts, seeds and test cases; shifts distinguished |
| REL-005 | Core metric package | REL-001 | AUROC/AUPRC, confusion, Brier/NLL, calibration bins and risk/coverage tested on known examples; degenerate groups flagged |
| REL-006 | MedMNIST loader and baseline model | REL-003 | One documented task; published split, preprocessing fit on train, fixed threshold and CPU smoke training |
| REL-007 | Calibration implementation | REL-005,006 | Validation-only temperature or Platt fitting; raw and calibrated probability comparisons; tests prevent test fitting |
| REL-008 | Corruption generator | REL-004,006 | Matched samples and at least 3 severities; image transformation sanity review; recorded seeds/parameters |
| REL-009 | R01-R03 experiment runner | REL-002,007,008 | Actual clean/shifted outputs, confidence intervals, reliability plots, failure slices and commands |
| REL-010 | WILDS Camelyon17 data and baseline | REL-003,006 | Official splits/grouping audited; fixed ID/OOD evaluation; compute-limited profile documented |
| REL-011 | Domain robustness variant | REL-010 | Strong ERM comparison plus one literature-justified variant; same test configuration; R04 report |

## P1 — uncertainty, monitoring and release regression
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| REL-012 | Confidence, entropy, MC dropout, ensemble adapters | REL-006 | Deterministic fixtures, repeat count, runtime notes; interfaces tested |
| REL-013 | Selective prediction evaluation | REL-005,012 | Fixed threshold and matched coverage both evaluated; abstention by available groups; R05 |
| REL-014 | OOD detector baselines | REL-010,012 | Confidence and embedding/energy detector with defined OOD labels and orientation; R06 metrics |
| REL-015 | Time-window monitoring simulator | REL-004 | No-shift/abrupt/gradual scenarios, delayed labels, replay order, true shift timestamps |
| REL-016 | Drift detection and thresholds | REL-015 | Fit on development no-shift windows, false alerts/delay/label availability evaluated on held-out replay (R07) |
| REL-017 | Candidate model regression suite | REL-009,013,016 | Plant known regressions; fixed release checks pass/fail/inconclusive; catches expected failures, no auto-deployment |
| REL-018 | Robustness/monitoring report and model card | REL-011,014,017 | Aggregate and per-slice errors, baselines, calibration, uncertainty, code/data manifest, negative results and reproducibility |

## P2 — extended studies (approval and resource dependent)
| ID | Task | Depends | Definition of done |
|---|---|---|---|
| REL-019 | Authorized clinical temporal cohort | REL-018 | DUA/credential status, precise prediction index/target/horizon, missing/censoring rules, patient and temporal split audit |
| REL-020 | Longitudinal reliability research | REL-019 | Compare temporal drift and calibration/abstention on locked cohort; delayed-label experiment with actual uncertainties |
| REL-021 | Synthetic clinical dialogue fixtures and rubric | REL-018 | Synthetic only, no private records, expert-reviewed rubric where available, deterministic constraint tests |
| REL-022 | Dialogue reliability benchmark | REL-021 | Grounding, policy/constraint, clarification errors and recovery; exact output/model/config/version, negative examples |
| REL-023 | Independent external validation and manuscript | REL-018 + appropriate data | Literature gap rechecked, external test, predeclared results and limitations; artifacts reviewed for rights |

## Milestone gates
M0 = REL-001–009 (first real benchmark); M1 = 010–014 (multi-site and uncertainty); M2 = 015–018 (replay and release); M3 = conditional expansion. Keep deployment out of scope. Prioritize measured robustness and valid error estimates over dashboards or additional model counts.
