"""Reference and matched-protocol baselines. Project maintainer: Shahab Baloochi."""
import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
from torch_geometric.nn.models import GCN, GIN

MODEL_NAMES = ("t036-invariant", "t036-xyz-gin", "gcn", "gin", "gine",
               "mean", "median", "counts", "radial")
LINEAR_NAMES = ("mean", "median", "counts", "radial")


class DistanceMessage(nn.Module):
    """Fixed-coordinate scalar update, following the T036 equations."""
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(2 * width + 1, width), nn.ReLU())
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU())
        self.residual = nn.Linear(width, width, bias=False)

    def forward(self, h, pos, edges):
        source, target = edges
        distance2 = (pos[source] - pos[target]).square().sum(-1, keepdim=True)
        messages = self.message(torch.cat((h[source], h[target], distance2), dim=-1))
        aggregate = h.new_zeros(h.shape).index_add(0, target, messages)
        return self.residual(h) + self.update(torch.cat((h, aggregate), dim=-1))


class DistanceGNN(nn.Module):
    def __init__(self, width=64, layers=2):
        super().__init__()
        self.embedding = nn.Embedding(100, width)
        self.layers = nn.ModuleList(DistanceMessage(width) for _ in range(layers))
        self.readout = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, data):
        h = self.embedding(data.z)
        for layer in self.layers:
            h = layer(h, data.pos, data.complete_edge_index)
        return self.readout(global_add_pool(h, data.batch, size=data.num_graphs))


class BondGNN(nn.Module):
    def __init__(self, kind, width=64, layers=4, xyz=False):
        super().__init__()
        self.kind, self.xyz = kind, xyz
        self.embedding = nn.Embedding(100, width)
        if xyz:
            self.pos_embed = nn.Linear(3, width)
            self.combine = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU())
        if kind == "gine":
            self.gnn = nn.ModuleList(
                GINEConv(nn.Sequential(nn.Linear(width, width), nn.ReLU(),
                                       nn.Linear(width, width)), edge_dim=4)
                for _ in range(layers))
        else:
            cls = GCN if kind == "gcn" else GIN
            self.gnn = cls(in_channels=width, hidden_channels=width,
                           out_channels=width, num_layers=layers, act="relu")
        self.readout = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, data):
        h = self.embedding(data.z)
        if self.xyz:
            h = self.combine(torch.cat((h, self.pos_embed(data.pos)), dim=-1))
        if self.kind == "gine":
            for conv in self.gnn:
                h = conv(h, data.edge_index, data.edge_attr).relu()
        else:
            h = self.gnn(h, data.edge_index)
        return self.readout(global_add_pool(h, data.batch, size=data.num_graphs))


def molecular_features(data, radial=False):
    """Per-element counts and optional centroid-relative squared radial sums."""
    elements = data.z.new_tensor([1, 6, 7, 8, 9])
    indicator = (data.z[:, None] == elements).to(torch.float64)
    counts = global_add_pool(indicator, data.batch, size=data.num_graphs)
    if not radial:
        return counts
    positions = data.pos.double()
    center = global_mean_pool(positions, data.batch, size=data.num_graphs)
    r2 = (positions - center[data.batch]).square().sum(-1, keepdim=True)
    moments = global_add_pool(indicator * r2, data.batch, size=data.num_graphs)
    return torch.cat((counts, moments), dim=-1)


class SimpleBaseline(nn.Module):
    """Train-only constants or ridge regression; no learned neural features."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        width = 10 if kind == "radial" else 5
        self.register_buffer("center", torch.zeros(width, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(width, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(width, 1, dtype=torch.float64))
        self.register_buffer("offset", torch.zeros(1, dtype=torch.float64))

    @torch.no_grad()
    def fit(self, loader, device, ridge=1e-4):
        targets, features = [], []
        for batch in loader:
            batch = batch.to(device)
            targets.append(batch.y.double())
            if self.kind in ("counts", "radial"):
                features.append(molecular_features(batch, self.kind == "radial"))
        y = torch.cat(targets)
        self.offset.copy_(torch.quantile(y.flatten(), .5).reshape(1)
                          if self.kind == "median" else y.mean(0))
        if features:
            x = torch.cat(features)
            self.center.copy_(x.mean(0))
            self.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-12))
            x = (x - self.center) / self.scale
            gram = x.T @ x
            regularizer = ridge * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
            self.weights.copy_(torch.linalg.solve(gram + regularizer, x.T @ (y - self.offset)))

    def forward(self, data):
        if self.kind in ("mean", "median"):
            return self.offset.expand(data.num_graphs, 1).to(data.y.dtype)
        x = molecular_features(data, self.kind == "radial")
        return (((x - self.center) / self.scale) @ self.weights + self.offset).to(data.y.dtype)


def make_model(name, width=64, layers=None):
    if name in LINEAR_NAMES:
        return SimpleBaseline(name)
    if name == "t036-invariant":
        return DistanceGNN(width, 2 if layers is None else layers)
    if name in ("t036-xyz-gin", "gcn", "gin", "gine"):
        kind = "gin" if name == "t036-xyz-gin" else name
        return BondGNN(kind, width, 4 if layers is None else layers,
                       xyz=name == "t036-xyz-gin")
    raise ValueError(f"Unknown model: {name}")
