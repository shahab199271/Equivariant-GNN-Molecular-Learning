"""QM9 data adapter and split provenance. Project: Shahab Baloochi."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.datasets import QM9

TARGETS = (
    ("mu", "D"), ("alpha", "bohr^3"), ("homo", "eV"), ("lumo", "eV"),
    ("gap", "eV"), ("r2", "bohr^2"), ("zpve", "eV"), ("u0", "eV"),
    ("u", "eV"), ("h", "eV"), ("g", "eV"), ("cv", "cal/(mol K)"),
    ("u0_atom", "eV"), ("u_atom", "eV"), ("h_atom", "eV"),
    ("g_atom", "eV"), ("A", "GHz"), ("B", "GHz"), ("C", "GHz"),
)
PROTOCOLS = {"t036": (21800, 17440, 2180, 420), "full": (130831, 110000, 10000, 1)}


def digest_ids(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def complete_edges(n):
    nodes = torch.arange(n, dtype=torch.long)
    src, dst = nodes.repeat_interleave(n), nodes.repeat(n)
    keep = src != dst
    return torch.stack((src[keep], dst[keep]))


def molecule_id(data):
    value = torch.as_tensor(data.idx)
    if value.numel() != 1 or value.is_floating_point() or int(value.item()) < 0:
        raise ValueError("Invalid original QM9 index")
    return int(value.item())


def eligible(dataset, max_heavy=None):
    rows = []
    for position in range(len(dataset)):
        item = dataset[position]
        if max_heavy is None or int((item.z != 1).sum()) <= max_heavy:
            rows.append((position, molecule_id(item)))
    if len({r[1] for r in rows}) != len(rows):
        raise ValueError("Duplicate molecule IDs")
    return rows


def make_manifest(rows, protocol, processed_hash):
    count, n_train, n_val, seed = PROTOCOLS[protocol]
    ids = [r[1] for r in rows]
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"{protocol} expected {count} unique molecules, got {len(ids)}")
    order = np.random.default_rng(seed).permutation(count)
    chunks = np.split(order, [n_train, n_train + n_val])
    splits = {name: [ids[int(i)] for i in chunk]
              for name, chunk in zip(("train", "val", "test"), chunks)}
    return {"schema": 1, "protocol": protocol, "seed": seed, "rng": "PCG64",
            "numpy_version": np.__version__, "processed_sha256": processed_hash,
            "ordered_ids_sha256": digest_ids(ids), "ids": splits,
            "split_sha256": {k: digest_ids(v) for k, v in splits.items()}}


def freeze_manifest(path, expected):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        observed = json.loads(path.read_text())
        if observed != expected:
            raise ValueError("Existing manifest differs: do not overwrite a frozen split")
        return observed
    with path.open("x") as stream:
        json.dump(expected, stream, indent=2)
        stream.write("\n")
    return expected


def validate_item(data):
    if data.z.ndim != 1 or data.z.dtype != torch.long or not len(data.z):
        raise ValueError("Invalid atomic numbers")
    if not torch.isin(data.z, torch.tensor([1, 6, 7, 8, 9], device=data.z.device)).all():
        raise ValueError("Unexpected QM9 element")
    if data.pos.shape != (len(data.z), 3) or not torch.isfinite(data.pos).all():
        raise ValueError("Invalid coordinates")
    if data.y.shape != (1, len(TARGETS)) or not torch.isfinite(data.y).all():
        raise ValueError("Invalid QM9 targets")
    edges = data.edge_index
    if edges.dtype != torch.long or edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("Invalid chemical edge shape")
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= len(data.z)):
        raise ValueError("Invalid chemical edge endpoints")
    if data.edge_attr.shape != (edges.shape[1], 4) or not torch.isfinite(data.edge_attr).all():
        raise ValueError("Invalid bond attributes")


class MolecularSubset(Dataset):
    def __init__(self, dataset, positions, target):
        self.dataset = dataset
        self.positions = list(positions)
        self.target = target
        if not 0 <= target < len(TARGETS):
            raise ValueError("Invalid target index")

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        item = self.dataset[self.positions[index]]
        validate_item(item)
        return Data(z=item.z.clone(), pos=item.pos.clone(),
                    edge_index=item.edge_index.clone(), edge_attr=item.edge_attr.clone(),
                    complete_edge_index=complete_edges(len(item.z)),
                    y=item.y[:, self.target:self.target + 1].clone(),
                    molecule_id=torch.tensor([molecule_id(item)], dtype=torch.long))


def training_statistics(subset):
    values = torch.cat([item.y for item in subset]).double()
    if not values.numel() or not torch.isfinite(values).all():
        raise ValueError("Invalid train targets")
    return {"mean": float(values.mean()), "std": float(values.std(unbiased=False)),
            "median": float(torch.quantile(values.flatten(), 0.5))}


def load_qm9(root, manifest_path, protocol="t036", target=5):
    # Never filter or transform the shared processed cache. Apply the subset by ID.
    raw = QM9(str(Path(root) / "pyg-2.7.0-unfiltered"))
    if len(raw) != 130831:
        raise ValueError(f"Unexpected full QM9 size: {len(raw)}")
    rows = eligible(raw, 8 if protocol == "t036" else None)
    fingerprint = file_sha256(raw.processed_paths[0])
    manifest = freeze_manifest(manifest_path, make_manifest(rows, protocol, fingerprint))
    positions = {identifier: position for position, identifier in rows}
    subsets = {name: MolecularSubset(raw, [positions[i] for i in ids], target)
               for name, ids in manifest["ids"].items()}
    return subsets, manifest
