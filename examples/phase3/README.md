# Phase 3 reproducibility artifacts

Generated locally with `rel run repeat --output runs/phase3` on synthetic data only.
See [protocol](../../experiments/phase3.md) for the predeclared plan and caveats.
Child manifests reference the parent commit at execution time; their source digest identifies the tested working-tree implementation. Runtime/platform may differ on rerun. The command retains complete child metric/case tables and models (where applicable) locally; only aggregate tables and manifests are versioned here.

60 seed-level and 180 descriptive/contrast metric rows; under severe contrast degradation, calibration still accepted 100% with 50% accepted-error across all three seeds. Calibration is not a shift safety guarantee.

Tests: 12 passed. No clinical validation.
