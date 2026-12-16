# Phase 4 — Controlled molecular benchmark (development protocol)

Maintainer: Shahab Baloochi. Proposed 2026-12-16, before Phase 4 training.

## Stage 4.1: validation-only engineering comparison

Use the identical T036 molecule IDs and R2 target (bohr²), 17,440 training and 2,180 validation molecules, seeds 42/420/2026. Preserve the existing test split; it has been used for earlier T036 baselines and is not a new independent confirmation set. No test-based selection.

Start with an independently implemented EGNN-style adapter based on Satorras et al. (2021), https://arxiv.org/abs/2102.09844; this is not a reproduction of their published QM9 experiment. An independent PaiNN-style adapter uses scalar/vector residual message and update blocks (Schütt, Unke and Gastegger, ICML 2021: https://proceedings.mlr.press/v139/schutt21a.html). It uses Gaussian radial features and bond-conditioned filters, not the official implementation. An optional official GotenNet backbone adapter now exists, pinned to upstream revision 44c945bccf5ae2cf68d61b2fd32ae1e5be3db8d6 (package 1.1.3, ICLR 2025, https://github.com/sarpaykent/GotenNet). Unlike the initial three backbones it does not consume bond attributes. It is not yet registered in the matched matrix: dependency compatibility, shape/symmetry tests and width selection must pass first. Record any differences from the original architectures. Compare full-225 ACMN and attention-225 under the existing settings. Train raw-target normalized models and common train-only mass-prior residual variants separately: the prior is a strong task-specific inductive bias and should not be confounded with backbone performance.

Proposed shared budget: 225 epochs, batch 32, Adam, initial LR 2e-4, cosine decay to 5%, weight decay 1e-8. Match parameters within 5% of 127611 where feasible; report actual counts, FLOPs where available, time, device and peak memory rather than claiming matched compute. Architecture-specific tuning, if later necessary, must use an equal and predeclared validation budget. Freeze exact widths and settings before starting the matrix. Use minimum validation MAE, earliest epoch on ties. Archive all seeds, failures, checkpoints, data IDs, predictions and resource measurements. Report mean and sample SD, and paired molecule-level error comparisons.

## TeachOpenCADD source cross-check

The live T036 tutorial (https://projects.volkamerlab.org/teachopencadd/talktorials/T036_e3_equivariant_gnn.html, checked 2026-12-16) confirms the <=8 heavy-atom filter, 21,800 molecules, complete directed non-self edges, target index 5 and 80/10/10 PCG64 split with seed 420. The original invariant tutorial uses atomic numbers and coordinates without chemical bond attributes, unlike the new Phase 4 adapters. Preserve the pinned historical notebook and split hashes; do not silently substitute the changing live tutorial or equate its test metrics with our validation metrics.

## Registered development matrix

See [phase4_comparison.json](../benchmarks/phase4_comparison.json). Six variants (ACMN, EGNN-style, PaiNN-style, each raw or mass-residual), three seeds, 225 epochs each, 4,050 total epochs if all complete. Provisional widths 64/76/58, respectively; the unit tests and trainer enforce parameter tolerance before training. Counts include trainable weights even when some terminal vector/coordinate updates do not influence scalar readout. Attention-225 is an archived historical control, not a new run in this initial matrix. The full matrix is not launched until smoke checks and audit tooling are verified. The new aggregate_phase4 module checks the exact registered matrix, hashes, epoch schedules, checkpoint selection, prediction IDs, parameter bounds, consistent device/software environments and predeclared paired seed and molecule-level error contrasts.

CPU or an installed compatible CUDA/ROCm PyTorch build (ROCm exposes the torch.cuda API):

    python -m scripts.train_phase4 --root data --manifest runs/t036-split.json --variant painn-mass --seed 42 --device cuda --output runs/phase4-painn-mass-42

The script rejects unavailable devices and split mismatch, saves best validation checkpoints and per-molecule validation predictions, and records timing and accelerator peak allocation. It does not evaluate test molecules. Use a matching software/data environment; GPU parity has not yet been executed.

## Stage 4.2: confirmation

Before any confirmatory training, freeze disjoint train/validation/test molecule IDs with the confirmatory test IDs excluded from all previously accessed T036 data. A standard full-QM9 split cannot automatically qualify because it may overlap previously used molecules. Record split and source hashes; compare against a common protocol on the same IDs and target units. Confirmatory settings and primary endpoints must be fixed before test evaluation. No SOTA claim from T036 validation or from incomparable literature numbers.

## Status

Stage 4.1 includes EGNN/PaiNN adapters, symmetry tests, a provisional shared matrix and a training entry point. The initial EGNN/PaiNN/comparison CI passed at 75e1390c8da7c721c1acda2820f1b0256a4b9731. A real-data smoke workflow (128 train, 64 validation, one epoch per variant) and an isolated upstream GotenNet compatibility workflow have been added. The latter uses a separate PyTorch 2.8 CPU environment to obtain compiled PyG extensions; its result must not be mixed into the main PyTorch 2.10 matrix. New CI, audit verification, accelerator validation and the full comparison remain pending. No Phase 4 accuracy measurements yet. The Phase 3.4 archive is a historical validation result, not a held-out result.

## Smoke and aggregation commands

    python -m scripts.smoke_phase4 --root data --manifest runs/t036-split.json
    python -m scripts.aggregate_phase4 --manifest runs/t036-split.json --inputs runs/phase4 --output runs/phase4-summary

The aggregate accepts only complete registered 225-epoch reports; it must reject the one-epoch smoke. Smoke MAEs must not be reported as benchmark accuracy.
