"""Train-only geometric priors and controlled ACMN variants."""
import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from geomol.acmn import CalibratedModel, CartesianMomentNet
from geomol.models import DistanceGNN


def mass_radial_features(data):
    """Element counts and squared radii about approximate molecular center of mass.

    Uses standard element masses, not isotope-resolved masses; a geometric
    regression proxy, not the electronic spatial extent integral.
    """
    z = data.z
    elements = z.new_tensor([1, 6, 7, 8, 9])
    indicator = (z[:, None] == elements).double()
    if not bool((indicator.sum(-1) == 1).all()):
        raise ValueError("Unsupported element")
    masses = indicator @ indicator.new_tensor([1.008, 12.011, 14.007, 15.999, 18.998403])
    pos = data.pos.double()
    n = data.num_graphs
    mass_total = global_add_pool(masses[:, None], data.batch, size=n)
    center = global_add_pool(masses[:, None] * pos, data.batch, size=n) / mass_total
    r2 = (pos - center[data.batch]).square().sum(-1, keepdim=True)
    return torch.cat((global_add_pool(indicator, data.batch, size=n),
                      global_add_pool(indicator * r2, data.batch, size=n)), dim=-1)


class MassRadialPrior(nn.Module):
    """Fixed ridge regression fitted to training molecules only."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(10, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(10, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(10, 1, dtype=torch.float64))
        self.register_buffer("offset", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, loader, device, ridge=1e-4):
        features, targets = [], []
        for batch in loader:
            batch = batch.to(device)
            features.append(mass_radial_features(batch))
            targets.append(batch.y.double())
        x, y = torch.cat(features), torch.cat(targets)
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-12))
        self.offset.copy_(y.mean(0))
        x = (x - self.center) / self.scale
        regularizer = ridge * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
        self.weights.copy_(torch.linalg.solve(x.T @ x + regularizer, x.T @ (y - self.offset)))
        self.fitted.fill_(True)

    def forward(self, data):
        if not bool(self.fitted):
            raise RuntimeError("Prior must be fitted on training data")
        x = (mass_radial_features(data) - self.center) / self.scale
        return (x @ self.weights + self.offset).to(data.y.dtype)


def make_refinement(spec, width=64, layers=2, channels=8, radial_count=16, cutoff=8.):
    backbone = spec["backbone"]
    if backbone == "distance":
        network = DistanceGNN(width, layers)
    elif backbone in ("scalar", "scalar-chemical", "moments"):
        angular = backbone == "moments"
        network = CartesianMomentNet(width, layers, channels, radial_count, cutoff,
                                     order=2 if angular else 0, mixed=angular,
                                     chemical=backbone != "scalar")
    else:
        raise ValueError("Unknown backbone")
    model = CalibratedModel(network, residual=True)
    if spec["prior"] == "mass":
        model.radial = MassRadialPrior()
    elif spec["prior"] != "centroid":
        raise ValueError("Unknown geometric prior")
    return model
