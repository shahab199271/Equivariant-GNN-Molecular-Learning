"""Fixed-coordinate Cartesian moment networks. Project: Shahab Baloochi."""
import math

import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from geomol.models import DistanceGNN, SimpleBaseline

VARIANTS = ("distance-normalized", "acmn-0", "acmn-1", "acmn-2",
            "acmn-3", "acmn-4", "acmn-4-radial")


def sum_nodes(values, receiver, n):
    return values.new_zeros((n,) + values.shape[1:]).index_add(0, receiver, values)


def geometry(pos, edges, cutoff, eps=1e-3):
    """Smooth damped direction and C1 cosine cutoff; no neighbor discontinuity."""
    source, receiver = edges
    r = pos[source] - pos[receiver]
    r2 = r.square().sum(-1)
    d = (r2 + eps**2).sqrt()
    u = r / d[:, None]
    # The envelope and its first derivative vanish at d == cutoff.
    envelope = .5 * (1 + torch.cos(math.pi * (d / cutoff).clamp(max=1)))
    outer = u[:, :, None] * u[:, None, :]
    eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
    q = outer - u.square().sum(-1)[:, None, None] * eye / 3
    return d, envelope, u, q


def aligned_bonds(data):
    """Align the four PyG chemical bond indicators to complete directed edges."""
    n = len(data.z)
    src, dst = data.complete_edge_index
    bond_src, bond_dst = data.edge_index
    output = data.edge_attr.new_zeros((src.numel(), 4))
    if not bond_src.numel():
        return output
    keys = bond_src * n + bond_dst
    keys, order = keys.sort()
    candidates = src * n + dst
    loc = torch.searchsorted(keys, candidates)
    safe = loc.clamp(max=keys.numel() - 1)
    matches = (loc < keys.numel()) & (keys[safe] == candidates)
    return torch.where(matches[:, None], data.edge_attr[order[safe]], output)


class GaussianRBF(nn.Module):
    def __init__(self, count, cutoff):
        super().__init__()
        if count < 2 or cutoff <= 0:
            raise ValueError("Invalid radial basis")
        self.register_buffer("centers", torch.linspace(0, cutoff, count))
        self.gamma = ((count - 1) / cutoff) ** 2

    def forward(self, d):
        return torch.exp(-self.gamma * (d[:, None] - self.centers).square())


class MomentLayer(nn.Module):
    """Local 0e/1o/2e moments; scalar state persists between layers."""
    def __init__(self, width, channels, radial_count, order, mixed, chemical):
        super().__init__()
        self.width, self.channels = width, channels
        self.order, self.mixed, self.chemical = order, mixed, chemical
        # Same scalar-message pathway for every ablation.
        gate_width = width + channels * ((order >= 1) + (order >= 2))
        edge_width = 2 * width + radial_count + (4 if chemical else 0)
        self.gate = nn.Sequential(nn.Linear(edge_width, width), nn.SiLU(),
                                  nn.Linear(width, gate_width))
        invariant_width = channels * ((order >= 1) + (order >= 2) + mixed)
        self.update = nn.Sequential(nn.Linear(2 * width + invariant_width, width),
                                    nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, h, edges, radial, envelope, u, q, bonds=None, return_moments=False):
        source, receiver = edges
        n = len(h)
        parts = [h[source], h[receiver], radial]
        if self.chemical:
            parts.append(bonds)
        w = self.gate(torch.cat(parts, dim=-1)) * envelope[:, None]
        degree = sum_nodes(envelope[:, None], receiver, n)
        normalizer = (1 + degree).sqrt()
        s = sum_nodes(w[:, :self.width], receiver, n) / normalizer
        features = [h, s]
        v = tensor = None
        c = self.channels
        if self.order >= 1:
            wv = w[:, self.width:self.width + c]
            v = sum_nodes(wv[:, :, None] * u[:, None, :], receiver, n) / normalizer[:, :, None]
            features.append(v.square().sum(-1))
        if self.order >= 2:
            wq = w[:, self.width + c:self.width + 2*c]
            tensor = sum_nodes(wq[:, :, None, None] * q[:, None, :, :], receiver, n)
            tensor = tensor / normalizer[:, :, None, None]
            features.append(tensor.square().sum((-1, -2)))
        if self.mixed:
            features.append(torch.einsum("nci,ncij,ncj->nc", v, tensor, v))
        updated = self.norm(h + self.update(torch.cat(features, dim=-1)))
        return (updated, v, tensor) if return_moments else updated


class CartesianMomentNet(nn.Module):
    def __init__(self, width=64, layers=2, channels=8, radial_count=16,
                 cutoff=8., order=2, mixed=True, chemical=True):
        super().__init__()
        if min(width, layers, channels) < 1 or order not in (0, 1, 2):
            raise ValueError("Invalid moment model configuration")
        if mixed and order != 2:
            raise ValueError("Mixed contraction requires rank-2 moments")
        self.cutoff, self.chemical = cutoff, chemical
        self.embedding = nn.Embedding(100, width)
        self.rbf = GaussianRBF(radial_count, cutoff)
        self.layers = nn.ModuleList(MomentLayer(width, channels, radial_count, order, mixed, chemical)
                                    for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, data, return_moments=False):
        h = self.embedding(data.z)
        edges = data.complete_edge_index
        d, envelope, u, q = geometry(data.pos, edges, self.cutoff)
        radial = self.rbf(d)
        bonds = aligned_bonds(data) if self.chemical else None
        moments = []
        for layer in self.layers:
            if return_moments:
                h, v, tensor = layer(h, edges, radial, envelope, u, q, bonds, True)
                moments.append((v, tensor))
            else:
                h = layer(h, edges, radial, envelope, u, q, bonds)
        return (h, moments) if return_moments else h

    def forward(self, data):
        h = self.encode(data)
        return self.head(global_add_pool(h, data.batch, size=data.num_graphs))


class CalibratedModel(nn.Module):
    """Train-only affine output normalization or radial-regression residual."""
    def __init__(self, network, residual=False):
        super().__init__()
        self.network = network
        self.radial = SimpleBaseline("radial") if residual else None
        self.register_buffer("offset", torch.zeros(1))
        self.register_buffer("scale", torch.ones(1))

    @torch.no_grad()
    def calibrate(self, train_loader, device):
        if self.radial is not None:
            self.radial.fit(train_loader, device)
        ys = []
        for data in train_loader:
            data = data.to(device)
            residual = data.y if self.radial is None else data.y - self.radial(data)
            ys.append(residual.double())
        y = torch.cat(ys)
        self.offset.copy_(y.mean().reshape(1))
        self.scale.copy_(y.std(unbiased=False).clamp_min(1e-6).reshape(1))

    def forward(self, data):
        base = 0 if self.radial is None else self.radial(data)
        return base + self.offset + self.scale * self.network(data)


def make_acmn(name, width=64, layers=2, channels=8, radial_count=16, cutoff=8.):
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant: {name}")
    if name == "distance-normalized":
        return CalibratedModel(DistanceGNN(width, layers))
    index = int(name.split("-")[1])
    backbone = CartesianMomentNet(width, layers, channels, radial_count, cutoff,
                                  order=min(index, 2), mixed=index >= 3, chemical=index >= 4)
    return CalibratedModel(backbone, residual=name.endswith("-radial"))
