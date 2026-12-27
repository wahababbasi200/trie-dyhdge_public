"""
loaders.py
----------
Neighbour-sampled batching for the structural encoder.

Why full-graph training does not scale here
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
GATv2 materialises one attention coefficient per edge per head. On the IBM-AML
test snapshot that is 5,078,345 edges x 4 heads x 128 channels x 4 bytes =
**~9.7 GiB for a single intermediate tensor**, before gradients, before the
second layer, and before anything else on the device. The train snapshot is
~6.8 GiB on the same arithmetic. Measured on PaySim at a smaller edge count, a
full-graph forward already wanted ~2.9 GiB and exhausted local CPU memory.

`NeighborLoader` instead samples a bounded neighbourhood around a batch of seed
nodes: with fan-out [25, 10] and a 2-layer model, each seed pulls at most
25 + 25*10 = 275 nodes, so peak memory depends on batch size rather than graph
size. Loss and metrics are computed on the **seed nodes only** — the first
`batch_size` rows of every batch, a PyG convention — so every labelled account
is scored exactly once per epoch.

What this changes about the model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Sampling is an approximation of full-graph message passing: a high-degree node
sees a random subset of its neighbours each epoch rather than all of them. That
is the standard trade (GraphSAGE, and every large-graph GNN since), it acts as
regularisation, and it is recorded in the run's results.json so the comparison
against full-graph runs on PaySim stays honest.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

logger = logging.getLogger(__name__)

# One seed pulls at most 25 + 25*10 = 275 nodes for a 2-layer model.
DEFAULT_FANOUT = [25, 10]
# Evaluation and export take EVERY neighbour. Sampling stays random under
# model.eval() -- dropout is disabled but neighbour selection is not -- so a
# sampled evaluation is not reproducible and feeds noise into early stopping
# and into exported embeddings. -1 means "all neighbours", which a test proves
# reproduces a full-graph forward exactly, so reported numbers are both
# deterministic and free of the sampling approximation. Memory is affordable
# because inference runs under no_grad in batches.
EVAL_FANOUT = [-1, -1]
DEFAULT_BATCH_SIZE = 2048
# Above this many edges, full-graph attention stops being reasonable on a
# single accelerator; see the module docstring for the arithmetic.
FULL_GRAPH_EDGE_LIMIT = 1_000_000


def snapshot_to_data(snapshot) -> Data:
    """Wrap a GraphSnapshot as a PyG Data object.

    `y` and `labeled` are carried on every node so a sampled batch can tell
    which of its rows are labelled seeds. Unlabelled nodes get y = 0 and
    labeled = False; they still participate in message passing.
    """
    n = snapshot.num_nodes
    y = torch.zeros(n, dtype=torch.float32)
    labeled = torch.zeros(n, dtype=torch.bool)
    y[snapshot.labeled_index] = snapshot.y
    labeled[snapshot.labeled_index] = True
    data = Data(x=snapshot.x, edge_index=snapshot.edge_index,
                edge_attr=snapshot.edge_attr, y=y)
    data.labeled = labeled
    return data


def should_sample(snapshot, limit: int = FULL_GRAPH_EDGE_LIMIT) -> bool:
    return snapshot.edge_index.shape[1] > limit


def attention_bytes(snapshot, heads: int, channels: int) -> int:
    """Size of one full-graph attention intermediate, for the log."""
    return snapshot.edge_index.shape[1] * heads * channels * 4


def make_loader(
    snapshot,
    batch_size: int = DEFAULT_BATCH_SIZE,
    fanout: Optional[Sequence[int]] = None,
    shuffle: bool = False,
    input_nodes: Optional[torch.Tensor] = None,
    num_workers: int = 0,
) -> NeighborLoader:
    """A loader over a snapshot's labelled nodes.

    `input_nodes` defaults to the snapshot's labelled accounts in their
    canonical order, so an unshuffled pass yields predictions aligned with
    `labeled_account_ids` — which is what embedding export depends on.
    """
    data = snapshot_to_data(snapshot)
    seeds = snapshot.labeled_index if input_nodes is None else input_nodes
    return NeighborLoader(
        data,
        num_neighbors=list(fanout or DEFAULT_FANOUT),
        input_nodes=seeds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def seed_slice(batch) -> slice:
    """Rows of a sampled batch that are the seed nodes.

    PyG places seeds first; `batch_size` on the batch is how many there are.
    Loss and metrics must use only these, or nodes sampled as neighbours get
    counted repeatedly and the effective class balance shifts.
    """
    return slice(0, batch.batch_size)


@torch.no_grad()
def predict_in_batches(
    model,
    snapshot,
    device: torch.device,
    batch_size: int = 4096,
    fanout: Optional[Sequence[int]] = None,
    return_embeddings: bool = False,
):
    """Score every labelled node, in canonical order.

    Returns probabilities, and optionally the 128-d embeddings alongside, so
    export does one pass instead of two.
    """
    model.eval()
    # Exhaustive by default: see EVAL_FANOUT.
    loader = make_loader(snapshot, batch_size=batch_size,
                         fanout=EVAL_FANOUT if fanout is None else fanout,
                         shuffle=False)
    probs: List[torch.Tensor] = []
    embeddings: List[torch.Tensor] = []
    for batch in loader:
        batch = batch.to(device)
        hidden = model.encoder(batch.x, batch.edge_index, batch.edge_attr)
        seeds = seed_slice(batch)
        logits = model.head(hidden[seeds]).squeeze(-1)
        probs.append(torch.sigmoid(logits).cpu())
        if return_embeddings:
            embeddings.append(hidden[seeds].cpu())
    scores = torch.cat(probs).numpy()
    if return_embeddings:
        return scores, torch.cat(embeddings).numpy()
    return scores
