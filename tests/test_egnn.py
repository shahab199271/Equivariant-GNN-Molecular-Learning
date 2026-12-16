"""Numerical tests for the independently implemented EGNN-style adapter."""
import pytest
import torch
from torch_geometric.data import Batch, Data

from geomol.data import complete_edges
from geomol.egnn import EGNNBaseline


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
def test_o3_and_translation(dtype, reflection):
    torch.manual_seed(4)
    data = Batch.from_data_list([molecule(), molecule(1)])
    data.pos, data.edge_attr = data.pos.to(dtype), data.edge_attr.to(dtype)
    model = EGNNBaseline(16, 3).to(dtype).eval()
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))
    if bool(torch.linalg.det(q) < 0) != reflection:
        q[:, 0] *= -1
    moved = data.clone()
    moved.pos = data.pos @ q.T + 1.7
    h, states = model.encode(data, True)
    h2, states2 = model.encode(moved, True)
    tol = 1e-4 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(h2, h, atol=tol, rtol=tol)
    torch.testing.assert_close(model(moved), model(data), atol=tol, rtol=tol)
    for (a, x), (b, x2) in zip(states, states2):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
        torch.testing.assert_close(x2, x @ q.T + 1.7, atol=tol, rtol=tol)


def test_permutation_and_batch_isolation():
    torch.manual_seed(5)
    mol = molecule()
    model = EGNNBaseline(16, 2).double().eval()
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


def test_coordinate_gradients_and_coincident_atoms():
    torch.manual_seed(6)
    mol = molecule()
    mol.pos[1] = mol.pos[0]
    data = Batch.from_data_list([mol, molecule(1)])
    data.pos.requires_grad_(True)
    model = EGNNBaseline(16, 3).double()
    y = model(data)
    assert y.shape == data.y.shape and torch.isfinite(y).all()
    loss = (y - data.y).square().mean()
    loss.backward()
    assert torch.isfinite(data.pos.grad).all()
    torch.testing.assert_close(data.pos.grad[:4].sum(0), torch.zeros(3, dtype=torch.float64),
                               atol=1e-9, rtol=0)
    # The final coordinate update does not feed the scalar output, so its
    # last-layer coordinate weights need not receive a property-loss gradient.
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.layers[0].coord[-1].weight.grad is not None
    torch.optim.Adam(model.parameters(), lr=1e-4).step()
    assert torch.isfinite(model(data)).all()
