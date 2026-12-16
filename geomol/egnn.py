"""Independent EGNN-style baseline for controlled Phase 4 experiments.

Inspired by Satorras et al., E(n) Equivariant Graph Neural Networks (2021),
https://arxiv.org/abs/2102.09844. This implementation uses complete directed
edges, optional chemical bond attributes, mean coordinate aggregation and
sum pooling. It is not the authors' official implementation or a
reproduction of published QM9 settings.
"""
import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from geomol.acmn import aligned_bonds, sum_nodes


class EGNNLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(2 * width + 5, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU())
        self.coord = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, 1, bias=False))
        nn.init.xavier_uniform_(self.coord[-1].weight, gain=.001)
        self.node = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(),
                                  nn.Linear(width, width))

    def forward(self, h, x, edges, bonds):
        src, dst = edges
        delta = x[dst] - x[src]
        r2 = delta.square().sum(-1, keepdim=True)
        messages = self.edge(torch.cat((h[dst], h[src], r2, bonds), dim=-1))
        count = sum_nodes(torch.ones_like(r2), dst, len(h)).clamp_min(1)
        shift = sum_nodes(delta * self.coord(messages), dst, len(h)) / count
        aggregate = sum_nodes(messages, dst, len(h))
        return h + self.node(torch.cat((h, aggregate), dim=-1)), x + shift


class EGNNBaseline(nn.Module):
    """Scalar O(3)-invariant molecular output; intermediate coordinates equivariant."""
    def __init__(self, width=64, layers=3):
        super().__init__()
        if width < 1 or layers < 1:
            raise ValueError("width and layers must be positive")
        self.embedding = nn.Embedding(10, width)
        self.layers = nn.ModuleList(EGNNLayer(width) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, data, return_states=False):
        h, x = self.embedding(data.z), data.pos
        bonds = aligned_bonds(data)
        states = []
        for layer in self.layers:
            h, x = layer(h, x, data.complete_edge_index, bonds)
            if return_states:
                states.append((h, x))
        return (h, states) if return_states else h

    def forward(self, data):
        h = self.encode(data)
        return self.head(global_add_pool(h, data.batch, size=data.num_graphs))
