# Frozen T036 full-training benchmark

Maintainer: Shahab Baloochi. Registered 2026-12-02 before the full training runs.

This is a reproduction on the T036 subset, not the 130,831-molecule full QM9 benchmark or a matched-compute comparison. All runs use R² in bohr², the same 17,440/2,180/2,180 split, raw targets, CPU batch size 32, Adam and validation-MAE checkpoint selection. Source model settings match the tutorial's code rather than its misleading GCN label.

The machine-readable plan is [benchmarks/t036_plan.json](../benchmarks/t036_plan.json). Actual split hashes and processed data hash were observed in [successful real-data smoke run 46750741246](https://github.com/shahab199271/Equivariant-GNN-Molecular-Learning/actions/runs/46750741246). Any mismatch is a hard failure, not an invitation to silently regenerate a split.

The neural matrix has six independent runs: three initialization/shuffle seeds (42, 420, 2026) per architecture. The original model-specific training budgets (25 and 100 epochs) are intentional. The four classical fits use train-only statistics or fixed ridge regression. All settings are fixed before evaluating the held-out test set. No test-based hyperparameter selection or selection of the best seed is allowed. Further architecture changes require a separate validation-driven protocol.

The workflow checks offline tests, prepares the dataset, freezes molecule IDs, trains each run, saves checkpoint, complete learning curves, validation/test predictions, environment and run metadata. Each runner independently validates the common manifest against its local data. The optional in-memory train/validation cache changes data loading cost only. Test samples are not cached or accessed by training. The aggregation script fails unless all 10 reports are present, checks epoch counts, configuration, target identity, per-molecule IDs, checkpoint hashes and recomputes metrics from CSV predictions. It reports mean and sample SD across three seeds, not a confidence interval. Deterministic classical fits have no estimated SD.

The 90-day workflow artifacts contain raw outputs; publish the audited summary and provenance as a separate reviewable results commit after execution completes. Do not claim reproduction based solely on a successful smoke test or an incomplete matrix. CPU timing is runner-specific and not a GPU benchmark. Dependency installation pins the primary packages; complete environments are recorded per run.

To rerun one registered run locally, first follow the QM9 setup documentation:

    python -m scripts.prepare_qm9 --root data --manifest runs/t036-split.json --protocol t036
    python -m scripts.benchmark_t036 verify --manifest runs/t036-split.json
    python -m scripts.benchmark_t036 run --root data --manifest runs/t036-split.json --output runs/inv-42 --model t036-invariant --seed 42
