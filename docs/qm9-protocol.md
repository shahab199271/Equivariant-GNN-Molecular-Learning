# QM9 data protocol

Maintainer: Shahab Baloochi. Implementation targets PyG 2.7.0. No data are bundled.

The unfiltered dataset cache is separate from the logical subset. Original QM9 indices (Data.idx, zero-based upstream SDF index) are preserved; never substitute positional indices for original molecule identity. Reject missing/duplicate IDs, unexpected counts, changed dataset fingerprint or changed manifest. The processed file SHA-256 binds the exact PyG serialization, not a universal dataset identity. A different processing environment may therefore require a new, explicitly named manifest.

- T036: <=8 heavy atoms, 21,800 molecules, split 17,440/2,180/2,180 with PCG64 seed 420 and dataset order preserved.
- Full: 130,831 molecules, split 110,000/10,000/10,831 with PCG64 seed 1. This is the project's proposed common split, not proof of identity with published GotenNet splits.
- Coordinates in angstrom; PyG already converts energy targets to eV; R2 in bohr^2, dipole in Debye. No extra conversion is applied.
- Each returned sample carries chemical edges, complete directed non-self edges, original ID and one selected target. PyG batching offsets edge indices; molecule_id does not contain "index" and must not be offset.
- Normalization statistics can only be fitted to the train subset. Real-data validation and raw source file checksums remain pending until first successful preparation.

Install with Python 3.11:
    pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements-research.txt
    python -m scripts.prepare_qm9 --root data --manifest runs/t036-split.json --protocol t036
    python -m pytest -q

Reference: https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.datasets.QM9.html
Source: https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/torch_geometric/datasets/qm9.py
T036 pinned: https://github.com/volkamerlab/teachopencadd/blob/834b9ff59af69e8ba8d42aae23e92c15eb734ef0/teachopencadd/talktorials/T036_e3_equivariant_gnn/talktorial.ipynb
