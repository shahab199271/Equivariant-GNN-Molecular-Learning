"""Offline data pipeline checks."""
import copy
import numpy as np
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from geomol.data import (MolecularSubset, complete_edges, eligible, freeze_manifest,
                         make_manifest, training_statistics, digest_ids, validate_item)


def sample(identifier=4, z=(6, 1), value=3.0):
    n = len(z)
    edges = complete_edges(n)
    return Data(idx=identifier, z=torch.tensor(z), pos=torch.arange(n * 3).reshape(n, 3).float(),
                edge_index=edges, edge_attr=torch.zeros(edges.shape[1], 4),
                y=torch.full((1, 19), value))


@pytest.mark.parametrize("n", [0, 1, 2, 9])
def test_complete_graph(n):
    edges = complete_edges(n)
    assert edges.shape == (2, n * (n - 1))
    assert not (edges[0] == edges[1]).any()
    assert len(set(map(tuple, edges.T.tolist()))) == n * (n - 1)


def test_batch_offsets_and_target_copy():
    source = [sample(4), sample(9, (8,))]
    subset = MolecularSubset(source, [0, 1], 5)
    batch = next(iter(DataLoader(subset, batch_size=2)))
    assert batch.y.shape == (2, 1)
    assert batch.molecule_id.tolist() == [4, 9]
    assert batch.complete_edge_index.tolist() == [[0, 1], [1, 0]]
    assert torch.equal(batch.batch[batch.complete_edge_index[0]],
                       batch.batch[batch.complete_edge_index[1]])
    subset[0].y.fill_(99)
    assert source[0].y[0, 5] == 3


def test_filter_and_duplicate_ids():
    source = [sample(3, (6,) * 9), sample(4), sample(8, (6,) * 8)]
    assert eligible(source, 8) == [(1, 4), (2, 8)]
    with pytest.raises(ValueError, match="Duplicate"):
        eligible([sample(4), sample(4)])


@pytest.mark.parametrize("protocol,count,train,val", [
    ("t036", 21800, 17440, 2180), ("full", 130831, 110000, 10000)])
def test_split_integrity(protocol, count, train, val, tmp_path):
    rows = [(i, i * 2 + 3) for i in range(count)]
    manifest = make_manifest(rows, protocol, "a" * 64)
    parts = manifest["ids"]
    assert [len(parts[k]) for k in ("train", "val", "test")] == [train, val, count-train-val]
    assert len(set(sum(parts.values(), []))) == count
    assert set(sum(parts.values(), [])) == {r[1] for r in rows}
    assert all(digest_ids(v) == manifest["split_sha256"][k] for k, v in parts.items())
    path = tmp_path / "manifest.json"
    assert freeze_manifest(path, manifest) == freeze_manifest(path, manifest)
    changed = copy.deepcopy(manifest)
    changed["processed_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="frozen"):
        freeze_manifest(path, changed)


def test_t036_order():
    rows = [(i, i) for i in range(21800)]
    manifest = make_manifest(rows, "t036", "a" * 64)
    expected = np.random.default_rng(420).permutation(21800)
    assert manifest["ids"]["train"] == expected[:17440].tolist()


def test_train_statistics_ignore_heldout_targets():
    source = [sample(1, value=1), sample(2, value=3), sample(3, value=5)]
    train = MolecularSubset(source, [0, 1], 5)
    before = training_statistics(train)
    source[2].y.fill_(1e6)
    assert training_statistics(train) == before == {"mean": 2., "std": 1., "median": 2.}


@pytest.mark.parametrize("field", ["pos", "y", "edge_index", "edge_attr", "z"])
def test_bad_input_rejected(field):
    data = sample()
    setattr(data, field, torch.tensor([float("nan")]))
    with pytest.raises(ValueError):
        validate_item(data)
