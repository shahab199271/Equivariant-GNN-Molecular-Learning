"""Shared O(3)-invariant molecular encoder with property-specific scalar heads."""
import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from geomol.full_qm9 import PROPERTY_INDICES, PROPERTY_NAMES
from geomol.persistent import PersistentMomentNet


class MultiPropertyNet(nn.Module):
    """Independent property heads; no assumption of exact electronic constraints.

    Extensive-like heads use sums, intensive-like heads mean pools. Outputs
    are normalized by training-only statistics, then restored to native units.
    The existing single-target mass-prior model remains a separate baseline.
    """
    def __init__(self, width=64, layers=2, channels=8):
        super().__init__()
        self.encoder = PersistentMomentNet(width=width, layers=layers, channels=channels,
                                           attention=True)
        self.encoder.head = nn.Identity()
        self.heads = nn.ModuleDict({name:nn.Sequential(nn.Linear(width,width), nn.SiLU(),
                                                       nn.Linear(width,1))
                                    for name in PROPERTY_NAMES})
        self.register_buffer("offset", torch.zeros(len(PROPERTY_INDICES)))
        self.register_buffer("scale", torch.ones(len(PROPERTY_INDICES)))
        self.register_buffer("calibrated", torch.tensor(False))

    @torch.no_grad()
    def calibrate(self, train_loader, device):
        ys = []
        for batch in train_loader:
            ys.append(batch.y.to(device, dtype=torch.float64))
        if not ys:
            raise ValueError("Empty training calibration")
        y = torch.cat(ys)
        if y.ndim != 2 or y.shape[1] != len(PROPERTY_INDICES) or not torch.isfinite(y).all():
            raise ValueError("Invalid property targets")
        self.offset.copy_(y.mean(0))
        self.scale.copy_(y.std(0, unbiased=False).clamp_min(1e-8))
        self.calibrated.fill_(True)

    def forward_normalized(self, data):
        h = self.encoder.encode(data)
        summed = global_add_pool(h, data.batch, size=data.num_graphs)
        count = global_add_pool(torch.ones_like(h[:, :1]), data.batch, size=data.num_graphs)
        mean = summed / count.clamp_min(1)
        extensive = {"alpha","r2","u0_atom"}
        return torch.cat([self.heads[name](summed if name in extensive else mean)
                          for name in PROPERTY_NAMES], dim=-1)

    def forward(self, data):
        if not bool(self.calibrated):
            raise RuntimeError("Calibrate on training targets first")
        return self.forward_normalized(data) * self.scale + self.offset

    def normalized_loss(self, data):
        if not bool(self.calibrated):
            raise RuntimeError("Calibrate on training targets first")
        return (self.forward_normalized(data) - (data.y-self.offset)/self.scale).square().mean()


def evaluate(model, loader, device):
    model.eval()
    absolute = torch.zeros(len(PROPERTY_INDICES), dtype=torch.float64, device=device)
    squared = absolute.clone()
    n = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            err = (model(data)-data.y).double()
            if err.shape != data.y.shape or not torch.isfinite(err).all():
                raise FloatingPointError("Invalid predictions")
            absolute += err.abs().sum(0)
            squared += err.square().sum(0)
            n += data.num_graphs
    if n == 0:
        raise ValueError("Empty evaluation")
    return {name:{"mae":float(absolute[i]/n), "rmse":float((squared[i]/n).sqrt()),"n":n}
            for i,name in enumerate(PROPERTY_NAMES)}
