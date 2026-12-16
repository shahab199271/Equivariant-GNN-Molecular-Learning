# Phase 3.4 — Higher-order moments, multiscale attention and adaptive readout

Maintainer: Shahab Baloochi.

Phase 3.3 completed 21/21 runs and 93 tests. Attention-Mass-150 achieved validation MAE 0.11568 ± 0.00314 bohr² across three seeds, compared with 0.21793 for Phase 3.2 and 0.15283 for local moments at 150 epochs. See [archived metrics](../results/acmn-advanced-2026-12-03.json) and [audited run](https://github.com/shahab199271/Equivariant-GNN-Molecular-Learning/actions/runs/47134167705). The same-duration comparison is not parameter-matched.

## New components

1. Multiscale attention: each edge/head learns a convex combination of four cosine-envelope powers (1, 2, 4, 8). They give different effective ranges within the common 8 Å support. Invariant gates, bounded scores and the existing null-mass normalization preserve smooth cutoff behavior.
2. Higher-order local moments: STF(u⊗u⊗u) = u_i u_j u_k − |u|²/5 (u_i δ_jk + u_j δ_ik + u_k δ_ij), transforming as 3o under O(3). Aggregate trainable invariant weights into rank-3 moments. Contract with persistent rank-2 and vector states to obtain vector and rank-2 residuals, respectively. Scalar contractions and smooth invariant state gates update the scalar state. Rank-3 moments are local, not persistent transported states.
3. Adaptive geometric readout: learn atomwise offset and squared-radius coefficients conditioned on invariant atomic states and pooled molecular context. Add the sum to the existing residual head; the fixed mass-centered train-only ridge prior is unchanged. This is a geometric inductive bias rather than an electronic-density integral.
4. Parameter-matched baseline: select the nearest multiple-of-four width of the existing attention model to the complete new architecture's trainable parameter count, preserving RNG state. Audit requires within 5%. FLOPs and wall-clock costs still differ.

## Registered comparison

| Variant | Epochs | Purpose |
|---|---:|---|
| attention-150 | 150 | Reproduce Phase 3.3 winner |
| attention-matched-150 | 150 | Widened existing attention, parameter control |
| multiscale-150 | 150 | Isolate multiscale envelope |
| rank3-150 | 150 | Add higher-order contractions |
| full-150 | 150 | Add adaptive physical readout |
| attention-225 | 225 | Longer training control |
| full-225 | 225 | Longer training, new architecture |

All seven configurations use frozen T036 train/validation IDs (17,440/2,180), seeds 42/420/2026, mass prior, Adam with initial LR 2e-4, cosine schedule, batch 32, two layers, eight moment channels and sixteen RBFs. Width 64 except matched control. 21 runs, 3,600 epochs. The 225-epoch comparisons change training budget and cosine duration. The validation-only aggregate audits source, software, data identities, checkpoints, schedules, predictions, and paired seed MAE deltas. A new MAE below 0.075 is an aspirational development target, not a measured result. No test tuning, no full-QM9 or SOTA claim.

Tests cover rank-3 permutation symmetry and trace, layerwise O(3) covariance including reflection, mass-centered radii, permutation and batch isolation, gradients, coincident atoms, cutoff, five model variants, zero envelope and parameter matching. Full-QM9, independent holdout and controlled external architectures are necessary before a general scientific claim. Repeated selection on this single validation split introduces selection bias; freeze a confirmatory protocol on previously unused molecules before claiming generalization.
