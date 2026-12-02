# Phase 3.1 — Adaptive Cartesian Moment Network

Maintainer: Shahab Baloochi. Proposed architecture, not an established novel contribution.

The first version uses fixed atom coordinates and a persistent scalar latent state. Each layer constructs local polar vector (1o) and symmetric traceless rank-2 (2e) moments from invariant, learned radial gates. Scalar contractions communicate angular information between layers; vector/tensor channels are not transported between layers yet. It is not a full tensor-product equivariant transformer.

For relative displacement r, use d = sqrt(r·r + eps²), u = r/d and Q = uuᵀ - (u·u)I/3. Gaussian radial basis features and a cosine cutoff give invariant weights. The cutoff and its first derivative vanish at its boundary. Each receiver sums weighted scalar, vector and tensor messages, dividing by sqrt(1 + sum cutoff weights). The invariants are squared vector norm, squared tensor Frobenius norm and VᵀQV. Scalar residual updates and LayerNorm preserve symmetry. Chemical gates optionally use aligned PyG bond-type indicators; no bond means all four indicators are zero. Complete graph edges are kept fixed. Cartesian tensors use nine stored components despite five independent components.

## Registered exploratory pilot

| Variant | Added feature |
|---|---|
| distance-normalized | Existing distance GNN plus train-only normalization |
| ACMN-0 | RBF, scalar messages, smooth cutoff and scalar update |
| ACMN-1 | Vector contractions |
| ACMN-2 | Rank-2 contractions |
| ACMN-3 | Mixed VᵀQV contraction |
| ACMN-4 | Chemical bond gates |
| ACMN-4-radial | Same backbone, train-only radial-regression residual |

All use 17,440 training and 2,180 validation molecules from the frozen T036 subset; 25 epochs, seed 42, width 64, two layers, batch 32, Adam 2e-4. ACMN uses eight moment channels, sixteen RBFs and cutoff 8 Å. The ordinary head predicts raw target through train-only affine normalization; the residual head fits the existing radial regression on train data and calibrates the neural correction to its residuals. The latter is a geometric proxy, not the electronic density integral. No test predictions or test metric are produced in this pilot.

This is a screening experiment, not an exact parameter- or FLOP-matched ablation: variants have different numbers of parameters and compute. The scalar control also differs from ACMN-0 in more than one component. Report parameter count, runtime, MAE and RMSE. The pilot alone cannot establish superiority. Re-run selected and control variants with three independent seeds, confirm on validation, compare against modern external baselines on a matched split, and register a separate untouched final holdout protocol before claiming accuracy improvements. The previously reported T036 test set is already observed and must not be used for iterative architecture selection.

Prior art and rationale: see [Research record 002](research/002-mathematics-and-design.md). No source code from external models is redistributed.
