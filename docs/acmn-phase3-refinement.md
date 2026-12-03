# Phase 3.2 — Residual learning and accuracy refinement

Maintainer: Shahab Baloochi.

Phase 3.1 completed with all seven models and all 63 tests passing. The best validation MAE was 1.10416 bohr² for ACMN-4-Radial (seed 42), compared with 3.31613 for the original distance reference at the same seed. ACMN-4 without the radial residual scored 8.31037. These are validation comparisons, not proof of superior test performance. See [archived pilot metrics](../results/acmn-pilot-2026-12-02.json) and [original audit](https://github.com/shahab199271/Equivariant-GNN-Molecular-Learning/actions/runs/46975064269).

## Registered refinement

| Variant | Backbone | Prior | Epochs | LR |
|---|---|---|---:|---|
| distance-radial | T036 distance | centroid | 25 | fixed |
| acmn-0-radial | scalar RBF | centroid | 25 | fixed |
| acmn-0-chemical-radial | scalar RBF + bonds | centroid | 25 | fixed |
| acmn-4-radial | vector/rank-2/mixed + bonds | centroid | 25 | fixed |
| acmn-4-radial-long | same moments | centroid | 75 | cosine |
| acmn-4-mass-long | same moments | mass | 75 | cosine |

All six configurations run seeds 42, 420 and 2026 with the same frozen T036 train/validation identities, width 64, two layers, batch 32, Adam and initial LR 2e-4. The mass prior changes only the center used in the ten ridge features (element counts plus per-element squared radii); standard masses approximate the center of mass, not an electronic density integral. Ridge fitting and residual scaling use train only. The long experiments jointly change training budget and schedule, not a pure LR ablation. The two long runs differ only in geometric center. Short runs are matched in epochs and width but not parameter count or FLOPs. The scalar chemical control separates angular contractions from adding bond indicators.

The audit checks all 18 experiments and 750 epochs, shared source/software and data hashes, LR schedule, best validation checkpoint, predictions, and per-seed metrics. It reports mean and sample SD, and descriptive paired seed differences. The previously observed T036 test set is not evaluated here; a new untouched final holdout protocol is needed before a confirmatory claim. No accuracy target is guaranteed. Phase 3.2 is still exploratory; even three seeds do not establish superiority across independent molecular splits.
