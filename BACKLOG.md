# Ordered implementation backlog

## Execution policy
All tasks below are open; this is the authoritative backlog. Work in dependency order, pick the earliest unblocked priority, and update task status with commit, tests, actual artifacts and unresolved limitations. One logical change per commit; run relevant tests, lint and smoke run before committing. Do not mark experiments complete before real execution and inspection. Record literature/source links and adversarial review in an experiment note before implementing each method. Do not regenerate the backlog instead of implementing open work. Reassess scope after actual pilot data, resource measurements and research review.

Statuses: OPEN / IN PROGRESS / BLOCKED / DONE. P0 = foundation/MVP; P1 = core research; P2 = expansion conditional on evidence/access. All acceptance criteria are engineering/research targets, not clinical standards. Every experiment must have versioned configuration, data provenance, fixed splits, actual results, code commit, reproduced commands and limitations. Negative results count; fabricated values never count.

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
