"""Optional adapter to the official GotenNet representation, without pretrained weights.

Upstream: https://github.com/sarpaykent/GotenNet
Reviewed revision: 44c945bccf5ae2cf68d61b2fd32ae1e5be3db8d6.
This uses the official geometric backbone and our scalar readout, not the
published QM9 training configuration. No chemical bond attributes are used.
"""
from importlib.metadata import version
import torch
from torch import nn
from torch_geometric.nn import global_add_pool


class GotenNetBaseline(nn.Module):
    def __init__(self, width=64, layers=2, cutoff=8.):
        super().__init__()
        from gotennet import GotenNetWrapper
        from gotennet.models.components.layers import CosineCutoff
        if version("gotennet") != "1.1.3":
            raise RuntimeError("Use the reviewed GotenNet 1.1.3 dependency")
        if width < 8 or width % 8 or layers < 1:
            raise ValueError("Width must be a positive multiple of eight")
        self.network = GotenNetWrapper(
            n_atom_basis=width, n_interactions=layers, n_rbf=16,
            cutoff_fn=CosineCutoff(cutoff=cutoff), max_z=100,
            num_heads=8, lmax=2, attn_dropout=0., edge_updates=True,
            scale_edge=False, sep_htr=True, sep_dir=True, sep_tensor=True,
            max_num_neighbors=64)
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, data):
        h, _ = self.network(data)
        if h.ndim == 3 and h.shape[1] == 1:
            h = h.squeeze(1)
        if h.ndim != 2 or h.shape[0] != len(data.z):
            raise ValueError("Unexpected upstream scalar representation shape")
        return global_add_pool(self.head(h), data.batch, size=data.num_graphs)
