"""Check parameter budget and train-only calibration across Phase 4 models."""
import json
from pathlib import Path
import pytest
import torch
from torch_geometric.data import Data, Batch
from geomol.data import complete_edges
from geomol.comparison import make_comparison

PLAN = json.loads((Path(__file__).resolve().parents[1] /
                   "benchmarks/phase4_comparison.json").read_text())


@pytest.mark.parametrize("variant", list(PLAN["variants"]))
def test_registered_model(variant):
    spec = PLAN["variants"][variant]
    model = make_comparison(spec)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert abs(n - PLAN["reference_parameters"]) / PLAN["reference_parameters"] <= PLAN["parameter_tolerance"]
    graphs = []
    for i in range(2, 5):
        graphs.append(Data(z=torch.tensor([6] + [1]*(i-1)),
                           pos=torch.randn(i, 3), edge_index=torch.empty(2, 0, dtype=torch.long),
                           edge_attr=torch.empty(0, 4), complete_edge_index=complete_edges(i),
                           y=torch.tensor([[float(i)]])))
    data = Batch.from_data_list(graphs)
    model.calibrate([data], torch.device("cpu"))
    y = model(data)
    assert y.shape == data.y.shape and torch.isfinite(y).all()
    loss = (y-data.y).square().mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(p.grad is not None for p in model.parameters())
    torch.optim.Adam(model.parameters(), lr=1e-4).step()
    assert torch.isfinite(model(data)).all()
