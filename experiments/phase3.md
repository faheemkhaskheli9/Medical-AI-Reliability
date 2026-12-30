# Phase 3: fixed-data repeated training pilot

Backlog: REL-006–009, REL-012–013 (partial engineering acceptance only).

## Predeclared plan
1. Freeze the existing synthetic train/validation/test data and perturbation realizations.
2. Run three distinct training seeds; retain each child run manifest and metric/case table.
3. Compare calibrated minus raw Brier, NLL, ECE, coverage and accepted-error on the same corruption panel; freeze data and random perturbation realization, refit calibration on validation only for each model.
4. Export seed-level rows, descriptive mean, sample SD, range and valid count; compare matched conditions within each seed before summarizing.
5. Test duplicate seeds, missing/mismatched conditions and undefined endpoints. Retain all results, including negative ones.

Prior-art anchor: [existing literature review source](https://doi.org/10.1016/j.artmed.2026.103366); see the repository's LITERATURE_REVIEW.md for context. This is a repeatability engineering extension, not a verified novel medical method or new full-text review.

## Adversarial review
A fixed held-out dataset across training seeds is not independent population sampling. SD quantifies observed training-run variability only, not a patient confidence interval. No pooling case-seed rows as independent observations. Three seeds are exploratory; no significance tests or clinical conclusions. Keep methods and conditions separate; undefined metrics remain missing with explicit valid counts. No authorized medical datasets are available in this execution, and actual data terms/grouping audit and external validation remain open. This does not complete M0/M1.

## Executed results

60 seed-level and 180 descriptive/contrast metric rows; under severe contrast degradation, calibration still accepted 100% with 50% accepted-error across all three seeds. Calibration is not a shift safety guarantee.

Tests: 12 passed. See [example evidence](../examples/phase3/README.md).

Next: audit dataset terms/grouping and official MedMNIST-C corruptions; add delayed-label monitoring and independent site/task-null controls.
