"""Numerical checks of scalar invariance and vector covariance."""
import pytest
import torch
from torch_geometric.data import Batch
from geomol.painn import PaiNNBaseline
from torch_geometric.data import Data
from geomol.data import complete_edges


def molecule(n=4):
    z = torch.tensor([6, 8, 1, 7][:n])
    pos = torch.randn(n, 3, dtype=torch.float64)
    bonds = torch.tensor([[0, 1], [1, 0]]) if n > 1 else torch.empty(2, 0, dtype=torch.long)
    attr = torch.zeros(bonds.shape[1], 4, dtype=torch.float64)
    attr[:, 0] = 1
    return Data(z=z, pos=pos, edge_index=bonds, edge_attr=attr,
                complete_edge_index=complete_edges(n),
                y=torch.tensor([[float(n)]], dtype=torch.float64))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reflection", [False, True])
def test_o3(dtype, reflection):
    torch.manual_seed(21)
    data = Batch.from_data_list([molecule(), molecule(1)])
    data.pos, data.edge_attr = data.pos.to(dtype), data.edge_attr.to(dtype)
    model = PaiNNBaseline(16, 3).to(dtype).eval()
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))
    if bool(torch.linalg.det(q) < 0) != reflection:
        q[:, 0] *= -1
    moved = data.clone()
    moved.pos = data.pos @ q.T + 1.7
    s, states = model.encode(data, True)
    s2, states2 = model.encode(moved, True)
    tol = 1e-4 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(s, s2, atol=tol, rtol=tol)
    torch.testing.assert_close(model(data), model(moved), atol=tol, rtol=tol)
    for (a, v), (b, v2) in zip(states, states2):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
        torch.testing.assert_close(v2, v @ q.T, atol=tol, rtol=tol)


def test_permutation_and_batch():
    torch.manual_seed(22)
    mol = molecule()
    model = PaiNNBaseline(16, 2).double().eval()
    perm = torch.tensor([2, 0, 3, 1])
    inverse = torch.argsort(perm)
    pm = mol.clone()
    pm.z, pm.pos = mol.z[perm], mol.pos[perm]
    pm.edge_index = inverse[mol.edge_index]
    pm.complete_edge_index = inverse[mol.complete_edge_index].flip(1)
    y = model(Batch.from_data_list([mol]))
    torch.testing.assert_close(y, model(Batch.from_data_list([pm])), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(y[0], model(Batch.from_data_list([mol, molecule(3)]))[0],
                               atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("distance", [0., 8., 12.])
def test_gradients_and_cutoff(distance):
    torch.manual_seed(23)
    data = Batch.from_data_list([molecule(2)])
    data.pos = torch.tensor([[0., 0., 0.], [distance, 0., 0.]],
                            dtype=torch.float64, requires_grad=True)
    model = PaiNNBaseline(16, 3).double()
    y = model(data)
    g = torch.autograd.grad(y.sum(), data.pos)[0]
    assert torch.isfinite(y).all() and torch.isfinite(g).all()
    torch.testing.assert_close(g.sum(0), torch.zeros(3, dtype=g.dtype), atol=1e-9, rtol=0)
    if distance >= 8.:
        no_edges = data.clone()
        no_edges.complete_edge_index = torch.empty(2, 0, dtype=torch.long)
        torch.testing.assert_close(y, model(no_edges), atol=1e-10, rtol=1e-10)
        assert g.abs().max().item() < 1e-8
