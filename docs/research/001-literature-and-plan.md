# GeoMol-AI | Research decision record 001
**Date:** 2026-12-01  
**Status:** Literature-derived research plan; no new model training or measured results.  
**Scope:** Independent development of molecular property prediction models, starting from TeachOpenCADD T036 with original attribution. No repository created.

## 1. Evidence and architecture decisions

| Source | Finding | Proposed use |
|---|---|---|
| [TeachOpenCADD T036](https://projects.volkamerlab.org/teachopencadd/talktorials/T036_e3_equivariant_gnn.html) | Distance-only invariant scalar residual message passing, with a raw-coordinate GIN baseline (called GCN in the tutorial). Reported MAE about 3.45 vs 35.18 for electronic spatial extent on the filtered data. | Reproduce on the original split before extending; attribute Joschka Groß / TeachOpenCADD. |
| [EGNN, ICML 2021](https://proceedings.mlr.press/v139/satorras21a.html) | Equivariant coordinate updates using relative vectors scaled by invariant messages. | First equivariant reference; compare fixed and updated internal coordinates. |
| [PaiNN, ICML 2021](https://proceedings.mlr.press/v139/schutt21a.html) | Scalar/vector features propagate directional information; vector aggregation can capture angular information without explicit enumeration of triplets. | Primary simple geometric backbone. |
| [DimeNet++, 2020](https://arxiv.org/abs/2011.14115) | Directional edge message passing, radial and angular basis functions. | Explicit angular baseline. |
| [TorchMD-Net, ICLR 2022](https://arxiv.org/abs/2202.02541) | Equivariant Transformer for atomistic properties. | Strong attention-based reference. |
| [EquiformerV2, ICLR 2024](https://arxiv.org/abs/2306.12059) | Efficient eSCN convolution, higher-degree irreps and modified attention/normalization. | Higher-order reference, not default winner on QM9. |
| [GotenNet, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/64d4ff4fff788cdffe236f9ce8b09400-Abstract-Conference.html) | Geometry-aware tensor attention and hierarchical tensor refinement with E(3) equivariance. | Modern accuracy baseline. [Code](https://github.com/sarpaykent/GotenNet). |
| [E2Former, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/21f7b745f73ce0d1f9bcea7f40b1388e-Abstract-Conference.html) | Wigner-6j convolution transfers expensive tensor-product work from edges to nodes. | Later efficiency study; not a claim of linear total model complexity. |
| [EPT, Nature Communications, 10 Feb 2026](https://doi.org/10.1038/s41467-026-69185-7) | Multi-domain 3D denoising pretraining; 12-task QM9 evaluation. | Separate pretraining vs scratch track, with leakage controls. |
| [E2Former-V2, ICML 2026](https://proceedings.mlr.press/v306/huang26p.html) | Axis-aligned sparsification and fused Triton on-the-fly attention; authors report up to 20x kernel TFLOPS, with SPICE/OMol25 tests. | GPU optimization inspiration, not evidence of QM9 accuracy or 20x end-to-end speed. |
| [EST, arXiv v5, 9 Nov 2026](https://arxiv.org/html/2505.23086v5) | Spherical attention, approximate equivariance in finite sampling, task-dependent gains. | Optional late research ablation; retain exact-equivariant backbone. |
| [Global attention controlled study, 2026](https://doi.org/10.1186/s13321-026-01171-z) | Encoder-augmented PaiNN without global GPS attention can outperform attention variants on QM9 and other small regression tasks. | Test local-only against matched local+global architectures. |

## 2. External benchmark references (NOT project results)
Selected columns from EPT Table 1 ([full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13003020/)). Authors' reported or compiled MAEs. EPT split: 110,000 train / 10,000 validation / 10,831 test. Identical split identities, training budgets, and pretraining access across literature rows have not been independently verified.

| Model | Dipole (D) | HOMO (meV) | LUMO (meV) | Gap (meV) | R² (bohr²) | U0 (meV) |
|---|---:|---:|---:|---:|---:|---:|
| EGNN | 0.029 | 29.0 | 25.0 | 48.0 | 0.110 | 11.00 |
| DimeNet++ | 0.030 | 24.6 | 19.5 | 32.6 | 0.330 | 6.32 |
| PaiNN | 0.012 | 27.6 | 20.4 | 45.7 | 0.070 | 5.85 |
| TorchMD-Net | 0.011 | 20.3 | 18.6 | 36.1 | 0.033 | 6.15 |
| Equiformer | 0.011 | 15.0 | 14.0 | 30.0 | 0.251 | 6.59 |
| Frad | 0.010 | 15.3 | 13.7 | 27.8 | 0.342 | 5.33 |
| EPT-10 | 0.010 | 15.2 | 13.6 | 29.0 | 0.152 | 5.44 |

Separate reference: EST v5 Table 4 reports GotenNet-S vs GotenNet-S + EST: dipole 0.0075 vs 0.0070 D, gap 21.2 vs 31.2 meV, U0 3.71 vs 3.70 meV. Thus EST is not universally better. The table labels R² with bohr³, which is dimensionally inconsistent with [PyG QM9 documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html); do not use that column as a definitive benchmark until checked against original GotenNet data/code.

## 3. Candidate research hypothesis (unvalidated)
A target-conditioned readout on a fixed-coordinate, exact-equivariant scalar/vector backbone, with optional low-cost rank-2 moments and gated local chemical/nonbonded geometric interactions, may improve accuracy and label efficiency at matched parameter and training budgets. This is a hypothesis, not a novelty or performance claim. Compare with GotenNet, PaiNN, MACE/other many-body baselines before asserting originality.

Representations: scalar h_i, polar vector V_i, optional symmetric traceless Q_i. For unit direction u, Q(u)=u u^T - I/3. Under orthogonal R, u -> Ru, Q -> R Q R^T; invariant scalar gates can preserve this transformation law. Use invariant contractions, shared channel linear maps, symmetric aggregation and property-appropriate heads. For R², compare a learned correction to a centered nuclear-charge-weighted geometric moment; it is a proxy, not the electronic density integral. No target-derived input features.

## 4. Evaluation protocol (proposed)
- Track A: faithful reproduction of original T036, including its filtered QM9 (at most eight heavy atoms), split seed and training settings. Preserve provenance and report deviations.
- Track B: standard full QM9, 130,831 structures; fixed public split identities (110k/10k/10,831), 12 standard targets, explicit conversion of eV to meV. PyG provides 19 targets including derived quantities; report extras separately.
- Track C: label efficiency (5/10/25/50/100%) and OOD split by heavy-atom count; optional external QMugs/Molecule3D with compatible labels and units. Do not equate random-split performance with OOD performance.
- Train scratch and externally pretrained models separately. Verify training/pretraining overlap with validation/test by canonical molecular identity where feasible. Record any overlap uncertainty. Fit target scaling and atom references on training only.
- Baselines: mean/element counts, centered geometric moment for R², GIN/GCN/GINE, original T036, EGNN, PaiNN, DimeNet++, TorchMD-Net, GotenNet; later EquiformerV2/EPT. Compare matched data and evaluation; report parameter count, training steps, GPU hours and peak memory.
- Ablation: scalar only; scalar+vector; +rank-2; +chemical edges; +nonbonded edges; +invariant-gated long-range attention; +property-specific readout; +SSL. Use multiple seeds, same split, matched compute where possible. Select on validation only, then evaluate held-out test.
- Numerical symmetry tests: random rotations, translations, reflections, permutations, batched graph isolation, near-cutoff edges, coincident-point safeguards and gradient checks. Test in fp64/fp32; measure relative and absolute symmetry errors. For future energy/force tasks, derive forces from a differentiable energy and check consistency.
- Metrics: MAE in original physical units for each target, RMSE, seed mean/std, paired bootstrap CIs for differences where appropriate, per-size error, throughput, latency, peak VRAM. Avoid averaging raw heterogeneous units.
- Strong-result gate (provisional): reproducible improvement over strong matched reference on predeclared primary target(s), a confidence interval for improvement excluding zero, no meaningful symmetry or OOD regression, and documented accuracy/compute tradeoff. An aspirational 5% relative MAE reduction is a planning target, not a demonstrated result. Record null/negative results too.

## 5. Experiment ledger schema
Each run: run_id; timestamp; git commit; architecture; dataset version/hash; split hash; target/unit; seed; configuration; dependency versions; hardware; training budget; validation MAE; test MAE/RMSE; symmetry errors; runtime; peak memory; checkpoint checksum; logs; status; caveats. Store raw predictions and uncertainty estimates separately. Do not report literature values as personally reproduced or achieved results.

## 6. Status and next action
Literature review and selected benchmark verification completed to the extent described above. Selected primary PDF pages and full-text sections were inspected; not a line-by-line audit of every article or implementation. No training, GPU benchmarking, original experiments, or repository creation performed. Next: verify licenses and pinned upstream commits, retrieve reference code, and design the reproduction protocol before implementation.
