"""Offline baseline and optimizer tests with synthetic molecules."""
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from geomol.data import MolecularSubset, complete_edges
from geomol.models import MODEL_NAMES, LINEAR_NAMES, make_model
from geomol.training import run_epoch, fit_neural, seed_all


def batch_samples():
    result = []
    for i, n in enumerate((1, 3, 5, 2)):
        z = torch.tensor(([6, 1, 8, 1, 7])[:n])
        pos = torch.randn(n, 3)
        edges = complete_edges(n)
        result.append(Data(idx=i, z=z, pos=pos, edge_index=edges,
                           edge_attr=torch.zeros(edges.shape[1], 4),
                           y=torch.full((1, 19), float(i + 1))))
    return MolecularSubset(result, range(len(result)), 5)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_shape_finite_and_gradients(name):
    seed_all(1)
    loader = DataLoader(batch_samples(), batch_size=4)
    batch = next(iter(loader))
    model = make_model(name, width=8, layers=2)
    if name in LINEAR_NAMES:
        model.fit(loader, torch.device("cpu"))
    output = model(batch)
    assert output.shape == (4, 1)
    assert torch.isfinite(output).all()
    if name not in LINEAR_NAMES:
        output.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("name", ["t036-invariant", "gcn", "gin", "gine", "radial"])
@pytest.mark.parametrize("reflection", [False, True])
def test_invariant_predictions(name, reflection):
    seed_all(2)
    loader = DataLoader(batch_samples(), batch_size=4)
    data = next(iter(loader))
    model = make_model(name, width=8, layers=2).double().eval()
    data.pos = data.pos.double()
    data.edge_attr = data.edge_attr.double()
    data.y = data.y.double()
    if name == "radial":
        model.fit([data], torch.device("cpu"))
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if (torch.linalg.det(q) < 0) != reflection:
        q[:, 0] *= -1
    altered = data.clone()
    altered.pos = data.pos @ q + torch.tensor([2., -5., 3.], dtype=torch.float64)
    torch.testing.assert_close(model(data), model(altered), atol=1e-9, rtol=1e-9)


def test_weighted_mae_on_uneven_batches():
    seed_all(3)
    loader = DataLoader(batch_samples(), batch_size=3)
    model = make_model("mean")
    metrics, rows = run_epoch(model, loader, torch.device("cpu"), collect=True)
    assert metrics["mae"] == 2.5
    assert metrics["mse"] == 7.5
    assert metrics["n"] == len(rows) == 4


def test_checkpoint_selection(tmp_path):
    seed_all(4)
    data = batch_samples()
    train = DataLoader(torch.utils.data.Subset(data, [0, 1, 2]), batch_size=2)
    val = DataLoader(torch.utils.data.Subset(data, [3]), batch_size=1)
    model = make_model("t036-invariant", width=8)
    path = tmp_path / "best.pt"
    history, best_epoch = fit_neural(model, train, val, torch.device("cpu"),
                                     3, 1e-3, 1e-8, path)
    assert best_epoch == min(history, key=lambda row: row["val"]["mae"])["epoch"]
    metric, _ = run_epoch(model, val, torch.device("cpu"))
    assert metric["mae"] == history[best_epoch - 1]["val"]["mae"]
    assert path.is_file()


def test_single_molecule_batch_independence():
    seed_all(5)
    data = batch_samples()
    model = make_model("t036-invariant", width=8).eval()
    single = next(iter(DataLoader(data, batch_size=1)))
    combined = next(iter(DataLoader(data, batch_size=4)))
    torch.testing.assert_close(model(single)[0], model(combined)[0], atol=1e-6, rtol=1e-6)
