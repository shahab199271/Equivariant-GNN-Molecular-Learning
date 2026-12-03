# Phase 3.3 — Persistent equivariant Cartesian channels and adaptive attention

Maintainer: Shahab Baloochi.

Phase 3.2: 18/18 experiments and 72 tests passed. The mass-centered local moment model reached 0.21793 ± 0.01046 validation MAE (bohr²) on filtered QM9. See [archived metrics](../results/acmn-refinement-2026-12-03.json) and [audited run](https://github.com/shahab199271/Equivariant-GNN-Molecular-Learning/actions/runs/47113260882). The mass prior alone reached 2.12009, whereas the centroid prior alone reached 14.35626. These results establish a useful development direction, not independent test performance.

## Architecture

Persistent state per atom: invariant scalar h, polar vector V (1o) and symmetric traceless Q (2e). Coordinates remain fixed. Relative directions and local STF rank-2 moments are computed by the existing smooth geometry function. Bias-free channel maps act on feature channels, not Cartesian axes. Invariant gates depend on scalar states, radial bases, chemical bond indicators, V·u and Q:STF(uuᵀ). Vector messages combine u, transported V and Qu. Tensor messages combine local STF(uuᵀ), transported Q and STF(Vuᵀ). Each component transforms correctly under O(3), including reflections. Invariant gate weights, summation, residual connections and norm-based stabilization preserve equivariance. The scalar update uses squared norms and VᵀQV; pooled scalars predict a learned residual around the train-only mass prior.

The optional four-head attention uses invariant query-key products and geometric edge bias. Its bounded exponentiated scores are multiplied by the smooth cutoff and normalized by sqrt(1 + sum of incident weights). The non-attention version uses the same rule with fixed cutoff weights. This is smooth normalized gated attention, not standard softmax. It has no singularity at zero degree. No full SO(3) tensor-product transformer or established novelty is claimed.

## Controlled development protocol

All seven variants share the same 17,440 training and 2,180 validation molecules, identical data hashes, mass prior fitted on training only, three seeds, width 64, two layers, eight moment channels, sixteen RBFs, cutoff 8 Å, batch 32 and Adam 2e-4. The cosine schedule ends at 5% of the initial LR.

| Variant | Epochs | Purpose |
|---|---:|---|
| distance-mass-75 | 75 | Simple distance backbone with mass prior |
| scalar-chemical-mass-75 | 75 | Scalar RBF and bonds with mass prior |
| local-moments-mass-75 | 75 | Reproduce Phase 3.2 winner |
| persistent-mass-75 | 75 | Persistent equivariant state without attention |
| attention-mass-75 | 75 | Isolate attention against persistent model |
| local-moments-mass-150 | 150 | Longer training control |
| attention-mass-150 | 150 | Longer training with persistent attention |

21 runs, 2025 total epochs. Equal-epoch controls do not match parameter counts or FLOPs. The long experiments change both training duration and cosine duration. Comparisons are paired by training seed but share one validation split. All variants and hyperparameters are registered in [the plan](../benchmarks/acmn_advanced.json) before execution. Audit checks completeness, hashes, schedules, checkpoint selection and per-molecule validation predictions. The previous T036 test is not evaluated. Target MAE < 0.10 is aspirational, not guaranteed. Before independent final evaluation, freeze the selected configuration and reserve new molecular holdout identities not used in development. Full QM9, external baselines, other properties, GPU, and robust OOD evaluation remain pending.

The new tests cover per-layer transformations including reflections, permutation and edge-order invariance, batch isolation, symmetric tracelessness, coordinate gradient transformation, coincident atoms, cutoff, isolated nodes, and train-only calibrated forward/backward optimization. Passing these tests supports numerical symmetry, not prediction accuracy.
