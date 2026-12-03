"""Mathematical and numerical checks for the Cartesian moment backbone."""
import pytest
import torch
from torch_geometric.data import Data, Batch

from geomol.acmn import (VARIANTS, CartesianMomentNet, aligned_bonds, geometry,
                         make_acmn)
from geomol.data import complete_edges


def molecule(n=4):
    z = torch.tensor([6, 8, 1, 7][:n])
    pos = torch.randn(n, 3, dtype=torch.float64)
    bonds = torch.tensor([[0, 1], [1, 0]]) if n > 1 else torch.empty(2, 0, dtype=torch.long)
    attr = torch.zeros(bonds.shape[1], 4, dtype=torch.float64)
    attr[:, 0] = 1
    return Data(z=z, pos=pos, edge_index=bonds, edge_attr=attr,
                complete_edge_index=complete_edges(n), y=torch.tensor([[4.]], dtype=torch.float64))


@pytest.mark.parametrize("reflection", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_moment_and_prediction_symmetry(reflection, dtype):
    torch.manual_seed(29)
    data = Batch.from_data_list([molecule(), molecule(3)])
    data.pos = data.pos.to(dtype)
    data.edge_attr = data.edge_attr.to(dtype)
    model = CartesianMomentNet(width=16, channels=4).to(dtype=dtype).eval()
    rot, _ = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))
    if bool(torch.linalg.det(rot) < 0) != reflection:
        rot[:, 0] *= -1
    moved = data.clone()
    moved.pos = data.pos @ rot.T + torch.tensor([1., -2., 3.], dtype=dtype)
    h, a = model.encode(data, True)
    h2, b = model.encode(moved, True)
    tol = 2e-5 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(h, h2, atol=tol, rtol=tol)
    torch.testing.assert_close(model(data), model(moved), atol=tol, rtol=tol)
    for (v, q), (v2, q2) in zip(a, b):
        torch.testing.assert_close(v2, v @ rot.T, atol=tol, rtol=tol)
        torch.testing.assert_close(q2, rot @ q @ rot.T, atol=tol, rtol=tol)
        torch.testing.assert_close(q.diagonal(dim1=-2, dim2=-1).sum(-1),
                                   torch.zeros_like(q[..., 0, 0]), atol=tol, rtol=0)


@pytest.mark.parametrize("name", VARIANTS)
def test_all_variants_forward_backward(name):
    torch.manual_seed(12)
    model = make_acmn(name, width=16, channels=4).double()
    data = Batch.from_data_list([molecule(), molecule(1)])
    model.calibrate([data], torch.device("cpu"))
    output = model(data)
    assert output.shape == (2, 1) and torch.isfinite(output).all()
    output.square().mean().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_alignment_and_no_bonds():
    data = Batch.from_data_list([molecule(), molecule(1)])
    a = aligned_bonds(data)
    assert a.shape == (12, 4)
    assert int(a[:, 0].sum()) == 2
    src, dst = data.complete_edge_index
    assert a[(src == 0) & (dst == 1), 0].item() == 1
    assert a[(src == 0) & (dst == 2), 0].item() == 0
    assert aligned_bonds(Batch.from_data_list([molecule(1)])).shape == (0, 4)


def test_permutation_and_batch_isolation():
    torch.manual_seed(18)
    mol = molecule()
    model = CartesianMomentNet(width=16, channels=4).double().eval()
    original = Batch.from_data_list([mol])
    perm = torch.tensor([2, 0, 3, 1])
    inv = torch.argsort(perm)
    permuted = mol.clone()
    permuted.z, permuted.pos = mol.z[perm], mol.pos[perm]
    permuted.edge_index = inv[mol.edge_index]
    permuted.complete_edge_index = inv[mol.complete_edge_index]
    p = Batch.from_data_list([permuted])
    torch.testing.assert_close(model(original), model(p), atol=1e-10, rtol=1e-10)
    mixed = Batch.from_data_list([mol, molecule(3)])
    torch.testing.assert_close(model(original)[0], model(mixed)[0], atol=1e-10, rtol=1e-10)


def test_gradient_equivariance():
    torch.manual_seed(32)
    model = CartesianMomentNet(width=16, channels=4).double().eval()
    data = Batch.from_data_list([molecule()])
    data.pos.requires_grad_(True)
    g = torch.autograd.grad(model(data).sum(), data.pos)[0]
    rot, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    moved = data.clone()
    moved.pos = (data.pos.detach() @ rot.T + 1).requires_grad_(True)
    g2 = torch.autograd.grad(model(moved).sum(), moved.pos)[0]
    torch.testing.assert_close(g2, g @ rot.T, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(g.sum(0), torch.zeros(3, dtype=g.dtype), atol=1e-9, rtol=0)


@pytest.mark.parametrize("distance", [0., 1e-7, 7.999999, 8., 8.000001, 12.])
def test_geometry_finite_and_smooth(distance):
    pos = torch.tensor([[0., 0., 0.], [distance, 0., 0.]], dtype=torch.float64, requires_grad=True)
    _, c, u, q = geometry(pos, complete_edges(2), 8.)
    loss = c.sum() + (c[:, None] * u).square().sum() + (c[:, None, None] * q).square().sum()
    grad = torch.autograd.grad(loss, pos)[0]
    assert torch.isfinite(grad).all()
    if distance >= 7.999999:
        assert c.abs().max().item() < 1e-10
        assert grad.abs().max().item() < 1e-5


def test_train_calibration_ignores_heldout_targets():
    torch.manual_seed(22)
    model = make_acmn("acmn-4-radial", width=16, channels=4).double()
    train = Batch.from_data_list([molecule(), molecule(3)])
    test = Batch.from_data_list([molecule(2)])
    model.calibrate([train], torch.device("cpu"))
    state = {k: v.clone() for k, v in model.state_dict().items()}
    test.y.fill_(1e8)
    model.calibrate([train], torch.device("cpu"))
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, state[k])
