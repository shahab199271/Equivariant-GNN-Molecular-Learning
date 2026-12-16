"""Symmetry and numerical checks for Phase 3.4."""
import pytest
import torch
from torch_geometric.data import Data, Batch

from geomol.data import complete_edges
from geomol.higher_order import (HigherMomentNet, MultiScaleAttention, stf_rank3,
                                 mass_centered_r2, make_higher_order,
                                 parameter_count, matched_width)


def molecule(n=4):
    z = torch.tensor([6, 8, 1, 7][:n])
    pos = torch.randn(n, 3, dtype=torch.float64)
    bonds = torch.tensor([[0, 1], [1, 0]]) if n > 1 else torch.empty(2, 0, dtype=torch.long)
    attr = torch.zeros(bonds.shape[1], 4, dtype=torch.float64)
    attr[:, 0] = 1
    return Data(z=z, pos=pos, edge_index=bonds, edge_attr=attr,
                complete_edge_index=complete_edges(n),
                y=torch.tensor([[float(n)]], dtype=torch.float64))


def test_rank3_projection():
    torch.manual_seed(7)
    u = torch.randn(5, 3, dtype=torch.float64)
    t = stf_rank3(u)
    torch.testing.assert_close(t, t.transpose(-1, -2))
    torch.testing.assert_close(t, t.transpose(-2, -3))
    torch.testing.assert_close(t.diagonal(dim1=-2, dim2=-1).sum(-1),
                               torch.zeros_like(u), atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reflection", [False, True])
def test_layerwise_o3(dtype, reflection):
    torch.manual_seed(11)
    data = Batch.from_data_list([molecule(), molecule(3), molecule(1)])
    data.pos, data.edge_attr = data.pos.to(dtype), data.edge_attr.to(dtype)
    model = HigherMomentNet(width=16, layers=3, channels=4).to(dtype=dtype).eval()
    rot, _ = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))
    if bool(torch.linalg.det(rot) < 0) != reflection:
        rot[:, 0] *= -1
    moved = data.clone()
    moved.pos = data.pos @ rot.T + 1.3
    h, states = model.encode(data, True)
    h2, states2 = model.encode(moved, True)
    tol = 8e-5 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(h, h2, atol=tol, rtol=tol)
    torch.testing.assert_close(model(data), model(moved), atol=tol, rtol=tol)
    torch.testing.assert_close(mass_centered_r2(data), mass_centered_r2(moved), atol=tol, rtol=tol)
    for (s,v,t,r), (s2,v2,t2,r2) in zip(states, states2):
        torch.testing.assert_close(s, s2, atol=tol, rtol=tol)
        torch.testing.assert_close(v2, v @ rot.T, atol=tol, rtol=tol)
        torch.testing.assert_close(t2, rot @ t @ rot.T, atol=tol, rtol=tol)
        expected = torch.einsum("ia,jb,kd,ncabd->ncijk", rot, rot, rot, r)
        torch.testing.assert_close(r2, expected, atol=tol, rtol=tol)
        tr = r.diagonal(dim1=-2, dim2=-1).sum(-1)
        torch.testing.assert_close(tr, torch.zeros_like(tr), atol=tol, rtol=0)
        trace = t.diagonal(dim1=-2, dim2=-1).sum(-1)
        torch.testing.assert_close(trace, torch.zeros_like(trace), atol=tol, rtol=0)


def test_permutation_and_batch_isolation():
    torch.manual_seed(12)
    mol = molecule()
    model = HigherMomentNet(width=16, channels=4).double().eval()
    data = Batch.from_data_list([mol])
    perm = torch.tensor([2,0,3,1])
    inverse = torch.argsort(perm)
    pm = mol.clone()
    pm.z, pm.pos = mol.z[perm], mol.pos[perm]
    pm.edge_index = inverse[mol.edge_index]
    pm.complete_edge_index = inverse[mol.complete_edge_index].flip(1)
    p = Batch.from_data_list([pm])
    torch.testing.assert_close(model(data), model(p), atol=1e-10, rtol=1e-10)
    mixed = Batch.from_data_list([mol, molecule(3)])
    torch.testing.assert_close(model(data)[0], model(mixed)[0], atol=1e-10, rtol=1e-10)


def test_coordinate_gradients():
    torch.manual_seed(18)
    data = Batch.from_data_list([molecule()])
    model = HigherMomentNet(width=16, channels=4).double()
    # Exercise nonzero learned readout coefficients, not only zero initialization.
    with torch.no_grad():
        model.physical.net[-1].weight.normal_(std=.1)
    data.pos.requires_grad_(True)
    g = torch.autograd.grad(model(data).sum(), data.pos)[0]
    q, _ = torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))
    moved = data.clone()
    moved.pos = (data.pos.detach() @ q.T + 2).requires_grad_(True)
    g2 = torch.autograd.grad(model(moved).sum(), moved.pos)[0]
    torch.testing.assert_close(g2, g @ q.T, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(g.sum(0), torch.zeros(3,dtype=g.dtype), atol=1e-9, rtol=0)


@pytest.mark.parametrize("distance", [0., 1e-7, 7.999999, 8., 8.000001, 12.])
def test_cutoff_and_coincident(distance):
    data = Batch.from_data_list([molecule(2)])
    data.pos = torch.tensor([[0.,0.,0.],[distance,0.,0.]], dtype=torch.float64,
                            requires_grad=True)
    # Disable atomwise radius readout here: it can depend on coordinates
    # even with zero interaction edges, by design.
    model = HigherMomentNet(width=16, channels=4, readout=False).double()
    y = model(data)
    grad = torch.autograd.grad(y.sum(), data.pos)[0]
    assert torch.isfinite(y).all() and torch.isfinite(grad).all()
    if distance >= 7.999999:
        assert grad.abs().max().item() < 1e-5
        no_edges = data.clone()
        no_edges.complete_edge_index = torch.empty(2,0,dtype=torch.long)
        torch.testing.assert_close(y, model(no_edges), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("kind", ["attention", "attention-matched", "multiscale", "rank3", "full"])
def test_forward_backward(kind):
    torch.manual_seed(29)
    data = Batch.from_data_list([molecule(), molecule(3)])
    model = make_higher_order({"prior":"mass","backbone":kind}, width=16,
                              channels=4).double()
    model.calibrate([data], torch.device("cpu"))
    output = model(data)
    assert output.shape == data.y.shape and torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.step()
    assert torch.isfinite(model(data)).all()


def test_parameter_matching_and_rng():
    torch.manual_seed(19)
    rng = torch.random.get_rng_state().clone()
    width = matched_width(64, 2, 8, 16, 8.)
    assert width >= 64 and width % 4 == 0
    assert torch.equal(rng, torch.random.get_rng_state())
    full = parameter_count(make_higher_order({"prior":"mass","backbone":"full"}))
    control = parameter_count(make_higher_order({"prior":"mass","backbone":"attention-matched"}))
    assert abs(full - control) / full <= .05


def test_multiscale_zero_envelope():
    layer = MultiScaleAttention(16, 8).double()
    h = torch.randn(3,16,dtype=torch.float64)
    src, dst = torch.tensor([0,2]), torch.tensor([1,1])
    env = torch.tensor([0., .5], dtype=torch.float64, requires_grad=True)
    w = layer(h, src, dst, torch.randn(2,8,dtype=torch.float64), env)
    assert torch.equal(w[0], torch.zeros_like(w[0]))
    assert (w[1] > 0).all()
    grad = torch.autograd.grad(w.sum(), env)[0]
    assert torch.isfinite(grad).all()
