"""Higher-order Cartesian interactions and physics-guided residual readout.

Maintainer: Shahab Baloochi. Fixed-coordinate O(3) equivariant architecture.
Rank-3 local moments (3o) couple to persistent 1o and 2e states; rank-3
features themselves are recomputed locally, not transported between layers.
"""
import math
import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from geomol.acmn import aligned_bonds, geometry, sum_nodes, CalibratedModel
from geomol.persistent import (PersistentMomentNet, InvariantAttention,
                              stable_equivariant)
from geomol.refinement import MassRadialPrior


def stf_rank3(u):
    """Symmetric traceless rank-3 projection of u tensor u tensor u."""
    eye = torch.eye(3, dtype=u.dtype, device=u.device)
    cube = torch.einsum("...i,...j,...k->...ijk", u, u, u)
    trace = (torch.einsum("...i,jk->...ijk", u, eye)
             + torch.einsum("...j,ik->...ijk", u, eye)
             + torch.einsum("...k,ij->...ijk", u, eye))
    return cube - u.square().sum(-1)[..., None, None, None] * trace / 5


class MultiScaleAttention(InvariantAttention):
    """Per-edge, per-head learned mixture of four smooth radial envelopes.

    Powers 1, 2, 4 and 8 give different effective ranges but all have
    the same compact support. Not four independent hard neighbor graphs.
    """
    def __init__(self, width, edge_dim, heads=4):
        super().__init__(width, edge_dim, heads)
        self.scale_logits = nn.Linear(edge_dim, 4 * heads)
        nn.init.zeros_(self.scale_logits.weight)
        nn.init.zeros_(self.scale_logits.bias)
        self.register_buffer("powers", torch.tensor([1., 2., 4., 8.]))

    def forward(self, h, source, receiver, edge_features, envelope):
        q = self.query(h).reshape(len(h), self.heads, self.dim)
        k = self.key(h).reshape(len(h), self.heads, self.dim)
        logits = (q[receiver] * k[source]).sum(-1) / math.sqrt(self.dim)
        mixing = self.scale_logits(edge_features).reshape(-1, self.heads, 4).softmax(-1)
        # Factor out the envelope to maintain exact cutoff zeros and smoothness.
        # Integer polynomial powers avoid the derivative of 0**0.
        e = envelope[:, None]
        powers = torch.cat((torch.ones_like(e), e, e**3, e**7), dim=-1)
        effective = envelope[:, None] * (mixing * powers[:, None, :]).sum(-1)
        weights = effective * torch.exp(2 * torch.tanh(logits + self.bias(edge_features)))
        return weights / (1 + sum_nodes(weights, receiver, len(h))).sqrt()[receiver]


class Rank3Coupling(nn.Module):
    """Local 3o moments with invariant scalar and equivariant state updates."""
    def __init__(self, width, channels, radial_count):
        super().__init__()
        self.channels = channels
        hidden = max(width // 2, channels)
        self.weights = nn.Sequential(nn.Linear(2 * width + radial_count + 4, hidden),
                                     nn.SiLU(), nn.Linear(hidden, channels))
        self.gates = nn.Linear(width, 2 * channels)
        self.update = nn.Sequential(nn.Linear(width + 2 * channels, hidden),
                                    nn.SiLU(), nn.Linear(hidden, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, h, v, t, edges, radial, envelope, harmonic, bonds):
        src, dst = edges
        w = self.weights(torch.cat((h[src], h[dst], radial, bonds), dim=-1))
        w = w * envelope[:, None]
        degree = (1 + sum_nodes(envelope[:, None], dst, len(h))).sqrt()
        r = sum_nodes(w[..., None, None, None] * harmonic[:, None], dst, len(h))
        r = stable_equivariant(r / degree[..., None, None, None])
        # 3o x 2e -> 1o, and 3o x 1o -> 2e via Cartesian contractions.
        rv = torch.einsum("ncijk,ncjk->nci", r, t)
        rt = torch.einsum("ncijk,nck->ncij", r, v)
        # Remove roundoff trace and symmetrize explicitly.
        rt = .5 * (rt + rt.transpose(-1, -2))
        trace = rt.diagonal(dim1=-2, dim2=-1).sum(-1)
        rt = rt - trace[..., None, None] * torch.eye(3, device=rt.device, dtype=rt.dtype) / 3
        gv, gt = self.gates(h).sigmoid().chunk(2, dim=-1)
        vn = stable_equivariant(v + gv[..., None] * rv)
        tn = stable_equivariant(t + gt[..., None, None] * rt)
        invariants = torch.cat((r.square().sum((-1,-2,-3)),
                               torch.einsum("ncijk,nci,ncjk->nc", r, vn, tn)), dim=-1)
        hn = self.norm(h + self.update(torch.cat((h, invariants), dim=-1)))
        return hn, vn, tn, r


def mass_centered_r2(data):
    """Squared radii in angstrom^2, about the approximate mass center."""
    z = data.z
    indicator = (z[:, None] == z.new_tensor([1, 6, 7, 8, 9])).double()
    if not bool((indicator.sum(-1) == 1).all()):
        raise ValueError("Unsupported element")
    mass = indicator @ indicator.new_tensor([1.008, 12.011, 14.007, 15.999, 18.998403])
    pos = data.pos.double()
    total = global_add_pool(mass[:, None], data.batch, size=data.num_graphs)
    center = global_add_pool(mass[:, None] * pos, data.batch, size=data.num_graphs) / total
    return (pos - center[data.batch]).square().sum(-1, keepdim=True).to(data.pos.dtype)


class AdaptiveReadout(nn.Module):
    """Learned atomwise residual coefficients, conditioned on molecular context.

    The mass radial ridge prior remains fixed and train-only. This head is a
    geometric inductive bias, not a reconstruction of electron density.
    """
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * width + 1, width), nn.SiLU(),
                                 nn.Linear(width, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, data):
        context = global_add_pool(h, data.batch, size=data.num_graphs)
        count = global_add_pool(torch.ones_like(h[:, :1]), data.batch, size=data.num_graphs)
        context = context / count.clamp_min(1)
        r2 = mass_centered_r2(data) / 10.
        coeff = self.net(torch.cat((h, context[data.batch], r2), dim=-1))
        atom = coeff[:, :1] + coeff[:, 1:] * r2
        return global_add_pool(atom, data.batch, size=data.num_graphs)


class HigherMomentNet(PersistentMomentNet):
    def __init__(self, width=64, layers=2, channels=8, radial_count=16,
                 cutoff=8., multiscale=True, rank3=True, readout=True):
        super().__init__(width, layers, channels, radial_count, cutoff, attention=True)
        if multiscale:
            for layer in self.layers:
                layer.attention = MultiScaleAttention(width, radial_count + 4 + 4 * channels)
        self.coupling = (nn.ModuleList(Rank3Coupling(width, channels, radial_count)
                                      for _ in range(layers)) if rank3 else None)
        self.physical = AdaptiveReadout(width) if readout else None

    def encode(self, data, return_states=False):
        h = self.embedding(data.z)
        v = h.new_zeros(len(h), self.channels, 3)
        t = h.new_zeros(len(h), self.channels, 3, 3)
        edges = data.complete_edge_index
        d, envelope, u, q = geometry(data.pos, edges, self.cutoff)
        radial, bonds = self.rbf(d), aligned_bonds(data)
        harmonic = stf_rank3(u) if self.coupling is not None else None
        states = []
        for i, layer in enumerate(self.layers):
            h, v, t = layer(h, v, t, edges, radial, envelope, u, q, bonds)
            r = None
            if self.coupling is not None:
                h, v, t, r = self.coupling[i](h, v, t, edges, radial, envelope, harmonic, bonds)
            if return_states:
                states.append((h, v, t, r))
        return (h, states) if return_states else h

    def forward(self, data):
        h = self.encode(data)
        y = self.head(global_add_pool(h, data.batch, size=data.num_graphs))
        if self.physical is not None:
            y = y + self.physical(h, data)
        return y


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def matched_width(width, layers, channels, radial_count, cutoff):
    """Nearest scalar width (multiples of four) to the full architecture.

    Preserve the caller's RNG state; construction/counting uses CPU only.
    Matching parameters is not matching FLOPs or wall-clock compute.
    """
    with torch.random.fork_rng(devices=[]):
        target = parameter_count(HigherMomentNet(width, layers, channels, radial_count, cutoff))
        choices = range(width, 2 * width + 1, 4)
        return min(choices, key=lambda w: (abs(parameter_count(
            PersistentMomentNet(w, layers, channels, radial_count, cutoff, attention=True))
            - target), w))


def make_higher_order(spec, width=64, layers=2, channels=8, radial_count=16, cutoff=8.):
    if spec["prior"] != "mass":
        raise ValueError("Phase 3.4 requires the same mass prior")
    kind = spec["backbone"]
    if kind == "attention":
        network = PersistentMomentNet(width, layers, channels, radial_count, cutoff, attention=True)
    elif kind == "attention-matched":
        w = matched_width(width, layers, channels, radial_count, cutoff)
        network = PersistentMomentNet(w, layers, channels, radial_count, cutoff, attention=True)
    elif kind in ("multiscale", "rank3", "full"):
        network = HigherMomentNet(width, layers, channels, radial_count, cutoff,
                                  multiscale=True, rank3=kind != "multiscale",
                                  readout=kind == "full")
    else:
        raise ValueError("Unknown Phase 3.4 backbone")
    model = CalibratedModel(network, residual=True)
    model.radial = MassRadialPrior()
    return model
