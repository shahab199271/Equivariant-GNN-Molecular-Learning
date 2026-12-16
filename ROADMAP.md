# Research roadmap

Maintainer: Shahab Baloochi

- [x] Phase 0: research archive, reproducible synthetic validation and review of initial pull request.
- [x] Phase 1: QM9 data adapter, dataset checksums, molecule-ID split manifests, unit tests, train-only normalization.
- [x] Phase 2: independent T036 reproduction with three seeds and mean/median/counts/radial fits.
  - [ ] Matched-budget GCN, GIN/GINE and external reference comparisons remain pending.
- [x] Phase 3: ACMN architecture development.
  - [x] 3.1 Local Cartesian moments, chemical gates and radial residual pilot.
  - [x] 3.2 Mass-centered prior and three-seed residual refinement.
  - [x] 3.3 Persistent vector/tensor states and geometric attention; 21 audited validation runs.
  - [x] 3.4 Higher-order local moments, multiscale attention, adaptive readout and parameter-matched control; 21 audited validation runs.
- [ ] Phase 4: controlled comparison with EGNN, PaiNN and GotenNet, then additional directional/attention models where justified.
  - [ ] 4.1 Independent EGNN-style adapter and tests added; CI and matched training pending. See [protocol](docs/acmn-phase4-benchmark.md).
  - [ ] 4.2 Previously unused confirmatory molecules and frozen evaluation.
- [ ] Phase 5: label-efficiency and OOD tests, uncertainty, multiple seeds and paired error analyses.
- [ ] Phase 6: GPU profiling, sparse operations and potential Triton optimization only after correctness.
- [ ] Phase 7: scientific review, documented reproducibility and research release if supported by results.

## Acceptance criteria

Keep published reference values separate from measured results. Record source commit, dataset checksum, stable molecule IDs, split hash, target units, software/hardware, seeds, configuration, checkpoint hash, metrics and resource usage. Select using validation data only; report held-out test results after settings are frozen. Document negative results and limitations. A proposed 5% improvement is a hypothesis, not a result.

The first target is electronic spatial extent (R2), followed by dipole magnitude, HOMO-LUMO gap and U0. Study 003 describes the split audit and proposed benchmarks. The first audited T036 subset benchmark is complete; full-QM9 and multi-property training remain pending.
