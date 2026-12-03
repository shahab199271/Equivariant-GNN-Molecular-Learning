"""Persistent O(3)-equivariant Cartesian channels and invariant edge attention.

Project maintainer: Shahab Baloochi. Fixed positions, polar vectors (1o),
symmetric traceless tensors (2e), invariant scalars (0e).
"""
import math
import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from geomol.acmn import GaussianRBF, aligned_bonds, geometry, sum_nodes, CalibratedModel
from geomol.refinement import MassRadialPrior, make_refinement


def stf_outer(v, u):
    """Symmetric traceless part of the outer product, on final Cartesian axes."""
    a = v.unsqueeze(-1) * u.unsqueeze(-2)
    a = .5 * (a + a.transpose(-1, -2))
    trace = a.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    return a - trace[..., None, None] * eye / 3


def mix_channels(x, weight):
    """Bias-free channel mixing, commuting with every Cartesian O(3) action."""
    return torch.einsum("oc,nc...->no...", weight, x)


def stable_equivariant(x):
    norm2 = x.flatten(2).square().sum(-1).mean(-1)
    return x / (1 + norm2).sqrt().reshape((-1,) + (1,) * (x.ndim-1))


class InvariantAttention(nn.Module):
    """Smooth multi-head edge weights with null mass; no hard neighbor mask.

    Bounded logits and a cosine envelope keep zero-degree and cutoff cases
    finite. This is gated normalized aggregation, not standard softmax.
    """
    def __init__(self, width, edge_dim, heads=4):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.dim = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.bias = nn.Linear(edge_dim, heads)

    def forward(self, h, source, receiver, edge_features, envelope):
        q = self.query(h).reshape(len(h), self.heads, self.dim)
        k = self.key(h).reshape(len(h), self.heads, self.dim)
        logits = (q[receiver] * k[source]).sum(-1) / math.sqrt(self.dim)
        weights = envelope[:, None] * torch.exp(2 * torch.tanh(logits + self.bias(edge_features)))
        denom = (1 + sum_nodes(weights, receiver, len(h))).sqrt()
        return weights / denom[receiver]


class PersistentLayer(nn.Module):
    def __init__(self, width, channels, radial_count, attention=False, heads=4):
        super().__init__()
        if width % heads or channels % heads:
            raise ValueError("scalar and moment channels must be divisible by heads")
        self.width, self.channels, self.heads = width, channels, heads
        # Invariant radial/bond features and projections of source/receiver states.
        edge_dim = radial_count + 4 + 4 * channels
        self.message = nn.Sequential(nn.Linear(2 * width + edge_dim, width),
                                     nn.SiLU(), nn.Linear(width, width + 6 * channels))
        self.attention = InvariantAttention(width, edge_dim, heads) if attention else None
        self.vector_mix = nn.Linear(channels, channels, bias=False)
        self.tensor_mix = nn.Linear(channels, channels, bias=False)
        self.state_gate = nn.Linear(width, 2 * channels)
        self.update = nn.Sequential(nn.Linear(2 * width + 3 * channels, width),
                                    nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, h, v, t, edges, radial, envelope, u, q, bonds):
        src, dst = edges
        n, c = len(h), self.channels
        vs = mix_channels(v, self.vector_mix.weight)[src]
        ts = mix_channels(t, self.tensor_mix.weight)[src]
        axis = u[:, None, :]
        directional = torch.cat(((v[src] * axis).sum(-1), (v[dst] * axis).sum(-1),
                                 (t[src] * q[:, None]).sum((-1,-2)),
                                 (t[dst] * q[:, None]).sum((-1,-2))), dim=-1)
        features = torch.cat((radial, bonds, directional), dim=-1)
        raw = self.message(torch.cat((h[src], h[dst], features), dim=-1))
        if self.attention is None:
            weights = envelope[:, None] / (1 + sum_nodes(envelope[:, None], dst, n)).sqrt()[dst]
            weights = weights.expand(-1, self.heads)
        else:
            weights = self.attention(h, src, dst, features, envelope)
        ws = weights.repeat_interleave(self.width // self.heads, dim=-1)
        wc = weights.repeat_interleave(c // self.heads, dim=-1)
        scalar = sum_nodes(raw[:, :self.width] * ws, dst, n)
        a,b,d,e,f,g = (raw[:, self.width:].reshape(-1, 6, c) *
                       wc[:, None, :]).unbind(1)
        tu = (ts @ axis.unsqueeze(-1)).squeeze(-1)
        vm = a[..., None] * axis + b[..., None] * vs + d[..., None] * tu
        tm = (e[..., None, None] * q[:, None] + f[..., None, None] * ts
              + g[..., None, None] * stf_outer(vs, axis))
        vg,tg = self.state_gate(h).sigmoid().chunk(2, dim=-1)
        vn = stable_equivariant(v + vg[..., None] * sum_nodes(vm, dst, n))
        tn = stable_equivariant(t + tg[..., None, None] * sum_nodes(tm, dst, n))
        inv = torch.cat((vn.square().sum(-1), tn.square().sum((-1,-2)),
                         torch.einsum("nci,ncij,ncj->nc", vn, tn, vn)), dim=-1)
        hn = self.norm(h + self.update(torch.cat((h, scalar, inv), dim=-1)))
        return hn, vn, tn


class PersistentMomentNet(nn.Module):
    def __init__(self, width=64, layers=2, channels=8, radial_count=16,
                 cutoff=8., attention=False, heads=4):
        super().__init__()
        if layers < 1 or channels < 1 or width < 1 or cutoff <= 0:
            raise ValueError("Invalid architecture")
        self.channels, self.cutoff = channels, cutoff
        self.embedding = nn.Embedding(100, width)
        self.rbf = GaussianRBF(radial_count, cutoff)
        self.layers = nn.ModuleList(PersistentLayer(width, channels, radial_count, attention, heads)
                                    for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, data, return_states=False):
        h = self.embedding(data.z)
        v = h.new_zeros(len(h), self.channels, 3)
        t = h.new_zeros(len(h), self.channels, 3, 3)
        edges = data.complete_edge_index
        d, envelope, u, q = geometry(data.pos, edges, self.cutoff)
        radial, bonds = self.rbf(d), aligned_bonds(data)
        states = []
        for layer in self.layers:
            h, v, t = layer(h, v, t, edges, radial, envelope, u, q, bonds)
            if return_states:
                states.append((h, v, t))
        return (h, states) if return_states else h

    def forward(self, data):
        return self.head(global_add_pool(self.encode(data), data.batch, size=data.num_graphs))


def make_advanced(spec, width=64, layers=2, channels=8, radial_count=16, cutoff=8.):
    if spec["prior"] != "mass":
        raise ValueError("Phase 3.3 uses the same mass prior in every variant")
    if spec["backbone"] not in ("persistent", "persistent-attention"):
        return make_refinement(spec, width, layers, channels, radial_count, cutoff)
    network = PersistentMomentNet(width, layers, channels, radial_count, cutoff,
                                  attention=spec["backbone"] == "persistent-attention")
    model = CalibratedModel(network, residual=True)
    model.radial = MassRadialPrior()
    return model
