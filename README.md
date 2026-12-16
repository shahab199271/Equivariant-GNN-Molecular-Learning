# Equivariant GNN Molecular Learning

Geometric deep learning for three-dimensional molecular representations and quantum property prediction.

**Maintainer:** Shahab Baloochi  
**Status:** Active research and development — data pipeline and reference baselines. First audited T036 subset benchmark completed.

The project investigates a fixed-coordinate, symmetry-preserving Cartesian moment backbone (ACMN, provisional name) and compares it with established molecular graph networks. The starting reference is TeachOpenCADD T036, by Joschka Groß (2022). This is an independent development project, not the original tutorial.

## Current evidence

The initial NumPy moment probe and differentiable PyTorch probe have been executed on synthetic inputs. They test rotations, reflections, translations, permutation, batching, tensor trace, and (in the PyTorch probe) coordinate gradients and single-batch fitting. They do not measure molecular prediction accuracy.

| Study | Scope | Recorded result |
|---|---|---|
| 002 | NumPy, 100 trials per precision | Numerical assertions passed |
| 003 | PyTorch CPU, 20 trials per precision | FP64 max symmetry error 3.33e-16; FP32 4.77e-7 |
| 003 | Synthetic single-batch fit | Optimizer smoke test passed |
| QM9 | Real-data smoke (128 train, 64 validation, one epoch) | Passed; [recorded values](results/t036-smoke-2026-12-01.json) |

Both historical probes were rerun locally before repository initialization and their JSON outputs matched the archived results in the same software environment. Numerical tolerances, rather than bitwise agreement, are the appropriate cross-platform acceptance criterion.

## Reproduce the synthetic probes

Python 3.11 or newer is recommended. The recorded environment uses NumPy 2.3.5 and PyTorch 2.10.0 CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy==2.3.5
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python research/study002/symmetry_probe.py
python research/study003/validation.py
```

The second command regenerates its local results.json. Use a disposable checkout if preserving the historical output verbatim is important. These scripts do not download data or require a GPU.

## Research records

- [001 — Literature and experimental plan](docs/research/001-literature-and-plan.md)
- [002 — Mathematical design and source review](docs/research/002-mathematics-and-design.md)
- [003 — Dataset protocol and differentiable prototype](docs/research/003-dataset-and-prototype.md)
- [Roadmap](ROADMAP.md)
- [Attribution and provenance](NOTICE.md)

The records are dated historical working notes, not peer-reviewed findings; literature values must be checked against primary sources and must not be presented as reproduced results. The prototype is not a full ACMN implementation.

## First audited T036 benchmark

| Model | Test MAE (bohr²) |
|---|---:|
| Distance-only invariant GNN (3 seeds) | 3.3556 ± 0.1211 |
| Radial regression (single fit) | 14.1502 |
| XYZ-GIN (3 seeds) | 33.8045 ± 0.9097 |

See the [full results and limitations](results/t036-benchmark-2026-12-02.md). These are filtered-QM9 reference results, not ACMN, full-QM9 or state-of-the-art claims.

## Phase 3 — ACMN research

[Phase 3.1 architecture and validation-only pilot](docs/acmn-phase3.md): radial bases, invariant scalar updates, local equivariant Cartesian moments through rank 2, mixed contractions, chemical gates and train-only radial residual readout. The audited pilot reached validation MAE 1.10416 bohr² with ACMN-4-Radial (seed 42); see [pilot results](results/acmn-pilot-2026-12-02.json). The [Phase 3.2 refinement](docs/acmn-phase3-refinement.md) achieved validation MAE **0.21793 ± 0.01046** bohr² across three seeds using the mass-centered residual model ([audited metrics](results/acmn-refinement-2026-12-03.json)). [Phase 3.3](docs/acmn-phase3-advanced.md) achieved validation MAE **0.11568 ± 0.00314** bohr² over three seeds ([audited metrics](results/acmn-advanced-2026-12-03.json)) with persistent equivariant states and geometric attention. [Phase 3.4](docs/acmn-phase3-higher-order.md) investigates higher-order local contractions, multiscale attention, adaptive readout and a parameter-matched control. The audited Phase 3.4 Full-225 model achieved validation MAE **0.07397 ± 0.00131** bohr² across three seeds ([archived results](results/acmn-higher-order-2026-12-04.json)). No ACMN independent test-set result or novelty claim.

## Phase 4 — Controlled benchmarking

[Development protocol](docs/acmn-phase4-benchmark.md): independent EGNN- and PaiNN-style adapters, shared raw/mass-prior trainer and symmetry checks; comparative training and confirmatory results remain pending. The [live TeachOpenCADD T036 tutorial](https://projects.volkamerlab.org/teachopencadd/talktorials/T036_e3_equivariant_gnn.html) remains the original educational reference.

## QM9 pipeline and reference baselines

- [QM9 data protocol and setup](docs/qm9-protocol.md)
- [T036 reproduction protocol and training commands](docs/t036-reproduction.md)

Implemented: molecule-ID split manifests, data validation, distance-only scalar GNN, XYZ GIN, GCN/GIN/GINE, mean/median and train-only counts/radial regression. The real-data smoke workflow checks the pipeline on a small subset; it does not establish accuracy. Full T036 reproduction is specified in the [frozen experiment plan](docs/t036-full-benchmark.md); the first audited CPU benchmark is now complete. See [results](results/t036-benchmark-2026-12-02.md). Matched QM9 experiments remain pending.

No claim of state-of-the-art performance, established novelty, drug-discovery efficacy or production readiness is made.
