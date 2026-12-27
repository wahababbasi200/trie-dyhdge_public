"""
gat_model.py
------------
Structural encoder: 2-layer multi-head GATv2 over the transaction graph,
emitting a 128-d node embedding to match the semantic and temporal encoders,
plus the same downstream MLP head every other encoder uses (hidden (256, 128),
dropout 0.3) so standalone comparisons stay fair.

GATv2 rather than GAT because the attention here must condition on 12-d edge
features (amount, payment format, timing), and GATv2's strictly more
expressive attention (Brody 2022) is the standard choice when edge_dim is in
play. Mirrors the BiLSTM module's interface: encoder / classifier split,
`get_embedding`, `save_model` / `load_model`.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class GATEncoder(nn.Module):
    """Two GATv2 layers -> output_dim node embeddings."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_size: int = 128,
        heads: int = 4,
        output_dim: int = 128,
        dropout: float = 0.2,
        add_self_loops: bool = False,
    ) -> None:
        super().__init__()
        if hidden_size % heads:
            raise ValueError(f"hidden_size {hidden_size} must be divisible by heads {heads}")
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.output_dim = output_dim
        # add_self_loops defaults False because PyG implements it as
        # remove_self_loops() followed by add_self_loops(fill_value): it would
        # DELETE real self-transactions and replace their edge features with a
        # constant. IBM-AML has 591,212 genuine self-transactions (11.64% of
        # the graph, mostly Reinvestment) whose amount, format and timing are
        # real signal. Where a node has no self-loop it simply does not attend
        # to itself, which is standard for GAT without self-loops.
        self.conv1 = GATv2Conv(
            node_dim, hidden_size // heads, heads=heads,
            edge_dim=edge_dim, dropout=dropout, add_self_loops=add_self_loops,
            fill_value=0.0)
        self.conv2 = GATv2Conv(
            hidden_size, output_dim, heads=heads, concat=False,
            edge_dim=edge_dim, dropout=dropout, add_self_loops=add_self_loops,
            fill_value=0.0)
        # Residual skips. With add_self_loops=False a node does not attend to
        # itself, so without these its own features never reach its own
        # representation — only its neighbours' do. Measured on IBM-AML that is
        # fatal: the encoder scored ~1x the base rate while a RandomForest on
        # the very same node features scored 7.75x. The skip restores the
        # node's own signal while the real self-transaction edges stay intact
        # as genuine edges carrying their own attributes.
        self.skip1 = nn.Linear(node_dim, hidden_size)
        self.skip2 = nn.Linear(hidden_size, output_dim)
        self.act = nn.ELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv1(x, edge_index, edge_attr=edge_attr) + self.skip1(x))
        h = self.dropout(h)
        return self.conv2(h, edge_index, edge_attr=edge_attr) + self.skip2(h)


class GATClassifier(nn.Module):
    """GATEncoder + the shared downstream MLP head -> per-node fraud logit."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_size: int = 128,
        heads: int = 4,
        output_dim: int = 128,
        gat_dropout: float = 0.2,
        mlp_hidden_dims: Tuple[int, ...] = (256, 128),
        mlp_dropout: float = 0.3,
        add_self_loops: bool = False,
    ) -> None:
        super().__init__()
        self.hparams = {
            "node_dim": node_dim, "edge_dim": edge_dim,
            "hidden_size": hidden_size, "heads": heads,
            "output_dim": output_dim, "gat_dropout": gat_dropout,
            "mlp_hidden_dims": tuple(mlp_hidden_dims), "mlp_dropout": mlp_dropout,
            "add_self_loops": add_self_loops,
        }
        self.encoder = GATEncoder(node_dim, edge_dim, hidden_size, heads,
                                  output_dim, gat_dropout, add_self_loops)
        layers, dims = [], [output_dim] + list(mlp_hidden_dims)
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU(), nn.Dropout(mlp_dropout)]
        layers.append(nn.Linear(dims[-1], 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x, edge_index, edge_attr)).squeeze(-1)

    @torch.no_grad()
    def get_embedding(self, x: torch.Tensor, edge_index: torch.Tensor,
                      edge_attr: torch.Tensor) -> torch.Tensor:
        """128-d node embeddings for fusion export."""
        self.eval()
        return self.encoder(x, edge_index, edge_attr)


def save_model(model: GATClassifier, path: str) -> None:
    torch.save({"state_dict": model.state_dict(), "hparams": model.hparams}, path)


def load_model(path: str, map_location: str = "cpu") -> GATClassifier:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = GATClassifier(**payload["hparams"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
