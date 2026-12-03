"""Full-QM9 development split with novel holdout identities.

The entire historical T036 subset is assigned to training. Validation and
test are sampled only from the remaining molecules (nine heavy atoms).
This is a new, project-specific protocol, NOT the published DimeNet split.
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.datasets import QM9

from geomol.data import (TARGETS, molecule_id, digest_ids, file_sha256, make_manifest,
                         freeze_manifest, complete_edges, validate_item)

PROPERTY_INDICES = (0, 1, 2, 3, 4, 5, 12)
PROPERTY_NAMES = tuple(TARGETS[i][0] for i in PROPERTY_INDICES)
FULL_PROTOCOL = "full-v2-disjoint-t036"
FULL_SIZE = 130831
TRAIN_SIZE = 110000
VAL_SIZE = 10000
SPLIT_SEED = 20261203


def partition_ids(all_ids, seen_ids, n_train, n_val, seed):
    """Deterministic partition; all previously exposed IDs go to training."""
    all_ids, seen_ids = list(all_ids), list(seen_ids)
    if len(set(all_ids)) != len(all_ids) or len(set(seen_ids)) != len(seen_ids):
        raise ValueError("Duplicate molecule identities")
    if not set(seen_ids).issubset(all_ids):
        raise ValueError("Historical identities not contained in dataset")
    if not len(seen_ids) <= n_train < len(all_ids) or not 0 < n_val < len(all_ids) - n_train:
        raise ValueError("Invalid split sizes")
    rng = np.random.default_rng(seed)
    unseen = np.asarray(sorted(set(all_ids) - set(seen_ids)), dtype=np.int64)
    unseen = rng.permutation(unseen)
    needed = n_train - len(seen_ids)
    train = rng.permutation(np.asarray(sorted(seen_ids) + unseen[:needed].tolist(), dtype=np.int64))
    return {"train": train.tolist(), "val": unseen[needed:needed+n_val].tolist(),
            "test": unseen[needed+n_val:].tolist()}


def build_manifest(rows, historical, processed_hash):
    from scripts.benchmark_t036 import verify_manifest, read_json
    verify_manifest(read_json("benchmarks/t036_plan.json"), historical)
    if historical["processed_sha256"] != processed_hash:
        raise ValueError("QM9 processed dataset fingerprint changed")
    ids = [row[1] for row in rows]
    if len(ids) != FULL_SIZE:
        raise ValueError("Unexpected full QM9 size")
    seen = [i for values in historical["ids"].values() for i in values]
    splits = partition_ids(ids, seen, TRAIN_SIZE, VAL_SIZE, SPLIT_SEED)
    manifest = {"schema": 1, "protocol": FULL_PROTOCOL, "seed": SPLIT_SEED,
                "rng": "PCG64", "numpy_version": np.__version__,
                "processed_sha256": processed_hash, "ordered_ids_sha256": digest_ids(ids),
                "historical_t036_sha256": digest_ids(sorted(seen)),
                "historical_t036_split_sha256": historical["split_sha256"],
                "ids": splits, "split_sha256": {k: digest_ids(v) for k,v in splits.items()},
                "holdout_rule": "all historical T036 IDs in train; val/test outside T036"}
    audit_manifest(manifest, ids, seen)
    return manifest


def audit_manifest(manifest, all_ids, historical_ids):
    splits = manifest["ids"]
    if manifest["protocol"] != FULL_PROTOCOL or manifest["seed"] != SPLIT_SEED:
        raise ValueError("Wrong full protocol")
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Unexpected splits")
    expected = (TRAIN_SIZE, VAL_SIZE, FULL_SIZE-TRAIN_SIZE-VAL_SIZE)
    if tuple(len(splits[k]) for k in ("train", "val", "test")) != expected:
        raise ValueError("Wrong split sizes")
    joined = [i for k in ("train","val","test") for i in splits[k]]
    if any(type(i) is not int or i < 0 for i in joined):
        raise ValueError("Invalid molecule IDs")
    if len(set(joined)) != len(joined) or set(joined) != set(all_ids):
        raise ValueError("Incomplete or overlapping splits")
    if not set(historical_ids).issubset(splits["train"]):
        raise ValueError("Historical identity leaked into novel holdout")
    if manifest["historical_t036_sha256"] != digest_ids(sorted(historical_ids)):
        raise ValueError("Historical ID hash mismatch")
    if manifest["ordered_ids_sha256"] != digest_ids(all_ids):
        raise ValueError("Full ordered ID hash mismatch")
    if manifest["split_sha256"] != {k:digest_ids(v) for k,v in splits.items()}:
        raise ValueError("Split hash mismatch")


class MultiPropertySubset(Dataset):
    """Preserve native PyG units; explicit, ordered target columns."""
    def __init__(self, dataset, positions, indices=PROPERTY_INDICES):
        self.dataset, self.positions, self.indices = dataset, list(positions), tuple(indices)
        if not self.indices or len(set(self.indices)) != len(self.indices):
            raise ValueError("Missing or repeated targets")
        if any(type(i) is not int or not 0 <= i < len(TARGETS) for i in self.indices):
            raise ValueError("Unknown target")

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        item = self.dataset[self.positions[index]]
        validate_item(item)
        return Data(z=item.z.clone(), pos=item.pos.clone(),
                    edge_index=item.edge_index.clone(), edge_attr=item.edge_attr.clone(),
                    complete_edge_index=complete_edges(len(item.z)),
                    y=item.y[:, self.indices].clone(),
                    molecule_id=torch.tensor([molecule_id(item)], dtype=torch.long))


def load_full_qm9(root, manifest_path):
    """Return train/validation only. No test subset or test evaluation here."""
    raw = QM9(str(Path(root) / "pyg-2.7.0-unfiltered"))
    if len(raw) != FULL_SIZE:
        raise ValueError("Unexpected QM9 size")
    rows, small = [], []
    for position in range(len(raw)):
        item = raw[position]
        row = (position, molecule_id(item))
        rows.append(row)
        if int((item.z != 1).sum()) <= 8:
            small.append(row)
    fingerprint = file_sha256(raw.processed_paths[0])
    historical = make_manifest(small, "t036", fingerprint)
    expected = build_manifest(rows, historical, fingerprint)
    manifest = freeze_manifest(manifest_path, expected)
    positions = {identifier: position for position, identifier in rows}
    return {name: MultiPropertySubset(raw, [positions[i] for i in manifest["ids"][name]])
            for name in ("train","val")}, manifest
