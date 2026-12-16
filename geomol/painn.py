"""Independent PaiNN-style scalar/vector baseline, not the official implementation.

Reference: Schütt, Unke and Gastegger, ICML 2021,
https://proceedings.mlr.press/v139/schutt21a.html.
Uses a Gaussian radial basis, smooth cutoff and optional bond-conditioned
filters on complete directed edges. Coordinates are fixed. The readout is
a scalar sum; vector channels transform as polar vectors under O(3).
"""
import torch
from torch import nn
from torch_geometric.nn import global_add_pool
from geomol.acmn import GaussianRBF, aligned_bonds, geometry, sum_nodes


class PaiNNBlock(nn.Module):
    def __init__(self, width, radial_count, chemical=True):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, 3 * width))
        self.filter = nn.Linear(radial_count + 4 * int(chemical), 3 * width)
        self.mix = nn.Linear(width, 2 * width, bias=False)
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(),
                                    nn.Linear(width, 3 * width))

    def forward(self, s, v, edges, features, envelope, direction):
        src, dst = edges
        m = self.context(s[src]) * self.filter(features) * envelope[:, None]
        ms, mv, mr = m.chunk(3, dim=-1)
        s = s + sum_nodes(ms, dst, len(s))
        v = v + sum_nodes(mv[:, :, None] * v[src] +
                          mr[:, :, None] * direction[:, None, :], dst, len(s))
        a, b = self.mix(v.transpose(1, 2)).transpose(1, 2).chunk(2, dim=1)
        norm = (b.square().sum(-1) + 1e-8).sqrt()
        ds, dv, dot = self.update(torch.cat((s, norm), dim=-1)).chunk(3, dim=-1)
        s = s + ds + dot * (a * b).sum(-1)
        v = v + dv[:, :, None] * a
        return s, v


class PaiNNBaseline(nn.Module):
    def __init__(self, width=64, layers=3, radial_count=16, cutoff=8., chemical=True):
        super().__init__()
        if width < 1 or layers < 1:
            raise ValueError("width and layers must be positive")
        self.width, self.cutoff, self.chemical = width, cutoff, chemical
        self.embedding = nn.Embedding(10, width)
        self.rbf = GaussianRBF(radial_count, cutoff)
        self.layers = nn.ModuleList(PaiNNBlock(width, radial_count, chemical)
                                    for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, data, return_states=False):
        s = self.embedding(data.z)
        v = s.new_zeros(len(s), self.width, 3)
        edges = data.complete_edge_index
        d, envelope, direction, _ = geometry(data.pos, edges, self.cutoff)
        features = self.rbf(d)
        if self.chemical:
            features = torch.cat((features, aligned_bonds(data)), dim=-1)
        states = []
        for layer in self.layers:
            s, v = layer(s, v, edges, features, envelope, direction)
            if return_states:
                states.append((s, v))
        return (s, states) if return_states else s

    def forward(self, data):
        s = self.encode(data)
        return global_add_pool(self.head(s), data.batch, size=data.num_graphs)
