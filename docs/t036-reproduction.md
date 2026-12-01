# T036 reproduction protocol

Maintainer: Shahab Baloochi. Independent implementation of the published tutorial's model equations and training procedure; no upstream notebook is redistributed.

Pinned tutorial: https://github.com/volkamerlab/teachopencadd/blob/834b9ff59af69e8ba8d42aae23e92c15eb734ef0/teachopencadd/talktorials/T036_e3_equivariant_gnn/talktorial.ipynb

| Setting | Distance-only invariant GNN | XYZ GIN |
|---|---|---|
| Width | 64 | 64 |
| Message passing layers | 2 | 4 |
| Graph | Complete directed, no self loops | Chemical bonds |
| Geometry | Squared relative distance | Absolute XYZ |
| Epochs | 25 | 100 |
| Learning rate | 0.0002 | 0.0003 |
| Adam weight decay | 1e-8 | 1e-8 |
| CPU/GPU batch | 32/256 | 32/256 |
| Loss | MSE | MSE |
| Selection | Validation MAE | Validation MAE |

The tutorial labels its baseline GCN in parts of its narrative, but the code instantiates PyG GIN. Use the actual architecture name. Its reported test MAE values (3.446 vs 35.183 bohr^2) are reference values only. PyG version, initialization seed (explicitly set here), hardware and data processing may differ from the original; exact equality is not expected. Matching split positions assumes the same filtered ordering, to be checked with original IDs. Both models use unnormalized targets and no atom reference subtraction. The invariant GNN updates scalar features, not coordinates or vectors; it is not the coordinate-updating EGNN.

## Execution

Install dependencies as described in qm9-protocol.md. First freeze the T036 manifest. Use separate new output directories:

    python -m scripts.train_baseline --root data --manifest runs/t036-split.json --output runs/t036-inv-seed2026 --model t036-invariant
    python -m scripts.train_baseline --root data --manifest runs/t036-split.json --output runs/t036-xyz-seed2026 --model t036-xyz-gin

The default runs select the best validation checkpoint and do not evaluate the test data. After locking model and hyperparameters, run a final predetermined experiment in a fresh directory with --evaluate-test. A smoke run uses only 128 train and 64 validation molecules for one epoch; it cannot evaluate test data or support any accuracy claim.

For a matched experiment, explicitly set identical epochs, batch size, learning rate, width, layers and split manifest for both models (still different adjacency and parameter counts). This is only one matched-budget comparison; also report parameter counts and runtime. For the full dataset use --protocol full with a different manifest. Baselines mean, median, counts, radial, gcn, gin, gine are available. Counts/radial use train-only ridge regression (fixed regularizer); no target-derived features. Repeat with predetermined seeds, and use identical molecular IDs across models.

## Outputs

report.json records scope, target, versions, commit, configuration, selected checkpoint hash, split/cache hashes, graph-weighted validation MAE/MSE/RMSE, epoch history and training runtime. CSV predictions preserve molecule IDs. The best.pt checkpoint is stored locally. Offline CI uses synthetic fixtures; the real QM9 smoke workflow separately checks download, split creation and one-epoch training. A successful smoke job is not full benchmark reproduction.
