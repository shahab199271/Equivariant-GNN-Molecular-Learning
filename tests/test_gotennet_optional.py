"""Optional upstream integration checks; requires compiled PyG extensions."""
import os
import importlib.util
import pytest
import torch
from torch_geometric.data import Batch, Data
from geomol.gotennet_adapter import GotenNetBaseline

if os.getenv("REQUIRE_GOTENNET") == "1":
    import gotennet
else:
    pytest.importorskip("gotennet")


def graph():
    return Data(z=torch.tensor([6, 8, 1, 7]),
                pos=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
                y=torch.tensor([[2.]]))


def test_official_adapter():
    torch.manual_seed(51)
    model = GotenNetBaseline(32, 2).eval()
    data = Batch.from_data_list([graph(), graph()])
    y = model(data)
    assert y.shape == data.y.shape and torch.isfinite(y).all()
    q, _ = torch.linalg.qr(torch.randn(3,3))
    if torch.linalg.det(q) > 0:
        q[:,0] *= -1
    moved = data.clone()
    moved.pos = data.pos @ q.T + 1.
    torch.testing.assert_close(y, model(moved), atol=2e-4, rtol=2e-4)
    one = Batch.from_data_list([graph()])
    torch.testing.assert_close(y[0], model(one)[0], atol=2e-4, rtol=2e-4)
    model.train()
    loss = (model(data)-data.y).square().mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
