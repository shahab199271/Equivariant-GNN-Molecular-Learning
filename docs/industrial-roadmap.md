# Scientific AI for molecular and atomistic modelling — development roadmap

Maintainer: Shahab Baloochi.

This roadmap expands the original architecture-focused ACMN research without changing the registered Phase 3.4 experiment. It is an engineering and research plan, not a claim that the listed future capabilities already exist.

## Phase gates and deliverables

| Phase | Deliverable | Acceptance gate |
|---|---|---|
| 3.4 | Higher-order / multiscale ACMN | Complete matrix and audit, controlled validation gains, review before merge |
| 4 | Full QM9 and comparative benchmark | Freeze development and holdout IDs, train with common target units, compare matched-budget EGNN/PaiNN and other suitable baselines, record seed variance and compute |
| 5 | Seven-property model, then further supported targets | Per-property MAE/RMSE, independent single-task control, normalized multi-task objective, check gap consistency and size extrapolation |
| 6 | Neural interatomic potential | Train on reference energies and forces (rMD17 first, SPICE candidate), forces = negative coordinate gradient of predicted scalar energy, check symmetry, energy reference and units |
| 7 | Atomistic simulation | ASE calculator, geometry optimization and short NVE trajectories; energy drift, force errors, numerical stability, timing and failure cases |
| 8 | Self-supervised learning | Compare pretraining vs scratch at fixed label budgets, split by molecular identity |
| 9 | Molecular generation | Equivariant diffusion or flow matching, validity/uniqueness/novelty and physical sanity checks, no drug efficacy claims |
| 10 | HPC | Profile real GPU training and inference, sparse graph kernels, AMP, distributed training when justified, report speed/memory/accuracy |
| 11 | Research software | Versioned configs, tests, model cards, reproducible CLI and demo, technical report; publication only if supported by independent evidence |

## Foundation implemented in this PR

PyG QM9 provides 130,831 molecules and 19 target columns. The project-specific new protocol `full-v2-disjoint-t036` assigns every historical T036 molecule (21,800) to training. From the remaining 109,031 molecules, a deterministic random permutation assigns 88,200 additional train, 10,000 validation and 10,831 final test IDs. All new validation/test IDs lie outside T036 (nine heavy atoms); this is a size-conditioned holdout, **not** the standard random full-QM9 split. The old T036 test/validation labels may become training examples in this new protocol because they are not final holdouts. No independent full-QM9 performance is claimed; any future standard-split comparison must separately address previous exposure and train all controls under exactly the same protocol. The new final test is reserved; the development code returns only train and validation subsets. Freeze the resulting manifest before choosing models.

The multi-property baseline uses the existing persistent attention encoder and seven scalar heads: dipole magnitude (D), polarizability (bohr³), HOMO, LUMO and gap (eV), electronic spatial extent (bohr²), and U0 atomization energy (eV). Equal-weight normalized MSE and per-target train-only normalization prevent large-unit targets from automatically dominating the objective. Per-property predictions and metrics are in original units. The architecture uses sum pooling for extensive-like properties and mean pooling for other heads; this is a starting hypothesis, not a proof of physical additivity. There is no exact HOMO/LUMO/gap consistency constraint yet. The multi-task model is not a replacement for the previously validated single-property mass-prior model.

A separate real-QM9 smoke workflow checks the full split, data hashes, batching, all seven heads, finite gradients, calibration and per-property metrics using 128 training and 64 validation molecules for two epochs. This is an integration check, not a full benchmark, and does not evaluate the test set. Large-scale training starts only after architecture selection, protocol review and an appropriate compute budget.

## Learning and industrial portfolio

For each phase keep an engineering record: derivation, implementation, controlled comparison, failure analysis, reproducible command, and demonstrated limitations. For job interviews, be prepared to implement and explain the symmetry rules, message passing, loss normalization, data splits, automatic differentiation, numerical stability and GPU tradeoffs independently. Do not equate repository activity with independent scientific expertise.

References for future benchmark preparation (verify versions, splits, licenses, and units before importing code/data):

- PyG QM9: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html
- Revised MD17 reference dataset: https://archive.materialscloud.org/record/2020.82
- PyG MD17: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.MD17.html
- MACE ASE calculator: https://mace-docs.readthedocs.io/en/latest/guide/ase.html

Phase 6 is a different target/data problem from equilibrium QM9 scalar regression. Do not interpret QM9 R² accuracy as validation of molecular dynamics forces or material modelling. Periodic solids and stress require additional periodic-geometry infrastructure and separate benchmarks.
