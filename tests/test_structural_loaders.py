"""Tests for neighbour-sampled batching of the structural encoder.

The properties that matter: seeds are scored exactly once and in canonical
order (embedding export depends on it), loss is taken on seeds only, and the
sampling decision is driven by graph size rather than by a hardcoded dataset.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.structural_encoder.data import loaders
from src.structural_encoder.data.graph_builder import EdgeTable, build_all_snapshots
from src.structural_encoder.models.gat_model import GATClassifier


def _snapshots():
    """A graph dense enough that sampling actually drops neighbours."""
    rng = np.random.default_rng(0)
    n_accounts, n_edges = 60, 900
    src = [f"a{i}" for i in rng.integers(0, n_accounts, n_edges)]
    dst = [f"a{i}" for i in rng.integers(0, n_accounts, n_edges)]
    t = np.sort(rng.integers(0, 300, n_edges)).astype(np.int64)
    frame = pd.DataFrame({
        "src": src, "dst": dst, "t": t,
        "amount": rng.uniform(10, 1000, n_edges),
        "hour": t % 24, "dow": (t // 24) % 7,
        "type": rng.choice(["T1", "T2"], n_edges),
    })
    table = EdgeTable(frame=frame, numeric_cols=("amount",),
                      cyclical_cols={"hour": 24, "dow": 7},
                      categorical_cols=("type",))
    tables = {}
    for split, (lo, hi) in (("train", (0, 100)), ("val", (100, 200)),
                            ("test", (200, 300))):
        window = frame[(frame["t"] > lo) & (frame["t"] <= hi)] if split != "train" \
            else frame[frame["t"] <= hi]
        receivers = sorted(window["dst"].unique())
        tables[split] = pd.DataFrame(
            {"is_fraud_receiver": rng.integers(0, 2, len(receivers)).astype(np.int8),
             "window_end": np.int64(hi)},
            index=pd.Index(receivers, name="account_id"))
    return build_all_snapshots(table, tables)


@pytest.fixture(scope="module")
def snapshots():
    return _snapshots()


def _model(snap):
    torch.manual_seed(0)
    return GATClassifier(node_dim=snap.x.shape[1], edge_dim=snap.edge_attr.shape[1],
                         hidden_size=8, heads=2, output_dim=8,
                         gat_dropout=0.0, mlp_hidden_dims=(8,), mlp_dropout=0.0)


# ── Data wrapping ────────────────────────────────────────────────────────────

def test_snapshot_becomes_pyg_data_with_labels_on_the_right_nodes(snapshots):
    snap = snapshots["train"]
    data = loaders.snapshot_to_data(snap)
    assert data.num_nodes == snap.num_nodes
    assert data.edge_index.shape == snap.edge_index.shape
    assert bool(data.labeled.sum()) == bool(len(snap.y))
    assert int(data.labeled.sum()) == len(snap.labeled_index)
    assert torch.equal(data.y[snap.labeled_index], snap.y)
    # unlabelled nodes still participate in message passing
    assert data.num_nodes >= len(snap.labeled_index)


def test_sampling_decision_follows_graph_size(snapshots):
    small = snapshots["train"]
    assert not loaders.should_sample(small, limit=10_000)
    assert loaders.should_sample(small, limit=10)


def test_attention_bytes_matches_the_documented_arithmetic(snapshots):
    snap = snapshots["train"]
    got = loaders.attention_bytes(snap, heads=4, channels=128)
    assert got == snap.edge_index.shape[1] * 4 * 128 * 4


# ── Loader behaviour ─────────────────────────────────────────────────────────

def test_every_labelled_node_is_a_seed_exactly_once(snapshots):
    snap = snapshots["train"]
    loader = loaders.make_loader(snap, batch_size=8, fanout=[3, 2], shuffle=False)
    total = sum(batch.batch_size for batch in loader)
    assert total == len(snap.labeled_index)


def test_unshuffled_seed_order_is_canonical(snapshots):
    """Export writes rows in labeled_account_ids order, so an unshuffled pass
    must visit seeds in exactly that order."""
    snap = snapshots["train"]
    loader = loaders.make_loader(snap, batch_size=8, fanout=[3, 2], shuffle=False)
    visited = []
    for batch in loader:
        seeds = batch.n_id[loaders.seed_slice(batch)]
        visited.extend(seeds.tolist())
    assert visited == snap.labeled_index.tolist()


def test_seed_slice_covers_only_the_seeds(snapshots):
    snap = snapshots["train"]
    loader = loaders.make_loader(snap, batch_size=8, fanout=[3, 2])
    batch = next(iter(loader))
    seeds = loaders.seed_slice(batch)
    assert seeds.stop == batch.batch_size
    # every seed is a labelled node; the batch as a whole is not
    assert batch.labeled[seeds].all()
    assert batch.num_nodes >= batch.batch_size


def test_fanout_bounds_the_sampled_neighbourhood(snapshots):
    snap = snapshots["train"]
    tight = loaders.make_loader(snap, batch_size=4, fanout=[1, 1])
    loose = loaders.make_loader(snap, batch_size=4, fanout=[20, 20])
    tight_nodes = max(b.num_nodes for b in tight)
    loose_nodes = max(b.num_nodes for b in loose)
    assert tight_nodes < loose_nodes
    # a 2-layer seed pulls at most batch*(1 + f0 + f0*f1) nodes
    assert tight_nodes <= 4 * (1 + 1 + 1 * 1)


# ── Inference ────────────────────────────────────────────────────────────────

def test_batched_prediction_returns_one_score_per_labelled_node(snapshots):
    snap = snapshots["val"]
    model = _model(snap)
    scores = loaders.predict_in_batches(model, snap, torch.device("cpu"),
                                        batch_size=16, fanout=[5, 5])
    assert scores.shape == (len(snap.y),)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_batched_prediction_can_return_embeddings_aligned_with_scores(snapshots):
    snap = snapshots["val"]
    model = _model(snap)
    scores, embeddings = loaders.predict_in_batches(
        model, snap, torch.device("cpu"), batch_size=16, fanout=[5, 5],
        return_embeddings=True)
    assert embeddings.shape == (len(snap.y), model.hparams["output_dim"])
    assert len(scores) == len(embeddings)
    assert np.isfinite(embeddings).all()


def test_evaluation_is_reproducible(snapshots):
    """Regression: model.eval() disables dropout but NOT neighbour sampling, so
    sampled inference gave different predictions every call -- feeding noise
    into early stopping and making exported embeddings irreproducible. The
    default eval fan-out is exhaustive, so repeated inference must agree."""
    snap = snapshots["val"]
    model = _model(snap)
    first = loaders.predict_in_batches(model, snap, torch.device("cpu"), batch_size=16)
    second = loaders.predict_in_batches(model, snap, torch.device("cpu"), batch_size=16)
    assert np.array_equal(first, second)
    assert loaders.EVAL_FANOUT == [-1, -1]

    # and a deliberately sampled fan-out on a dense graph is NOT reproducible,
    # which is exactly why the default is exhaustive
    a = loaders.predict_in_batches(model, snap, torch.device("cpu"),
                                   batch_size=16, fanout=[1, 1])
    b = loaders.predict_in_batches(model, snap, torch.device("cpu"),
                                   batch_size=16, fanout=[1, 1])
    assert not np.array_equal(a, b)


def test_full_fanout_batched_prediction_matches_full_graph(snapshots):
    """With unlimited fan-out the sampled path sees every neighbour, so it must
    agree with a full-graph forward. This is what makes sampling an
    approximation of the same model rather than a different one."""
    snap = snapshots["val"]
    model = _model(snap)
    model.eval()
    with torch.no_grad():
        logits = model(snap.x, snap.edge_index, snap.edge_attr)
        expected = torch.sigmoid(logits[snap.labeled_index]).numpy()
    got = loaders.predict_in_batches(model, snap, torch.device("cpu"),
                                     batch_size=32, fanout=[-1, -1])
    assert np.allclose(got, expected, atol=1e-5)


# ── Training integration ─────────────────────────────────────────────────────

def _cfg(**gat):
    base = {"hidden_size": 8, "heads": 2, "output_dim": 8, "dropout": 0.0,
            "lr": 1e-2, "max_epochs": 3, "max_epochs_sampled": 2,
            "fanout": [4, 2], "batch_size": 16}
    base.update(gat)
    return {"models": {"gat": base, "downstream_mlp": {"hidden_dims": [8], "dropout": 0.0},
                       "training": {"early_stopping_patience": 10}}}


def test_sampled_training_runs_and_is_recorded(snapshots):
    from src.structural_encoder.training.train import train_gat

    model, history = train_gat(snapshots, _cfg(), seed=42,
                               device=torch.device("cpu"), sampled=True)
    assert history["sampled"] is True
    assert history["fanout"] == [4, 2]
    assert history["batch_size"] == 16
    assert len(history["train_loss"]) <= 2
    assert np.isfinite(history["train_loss"]).all()


def test_full_graph_training_still_works_and_is_labelled(snapshots):
    from src.structural_encoder.training.train import train_gat

    model, history = train_gat(snapshots, _cfg(), seed=42,
                               device=torch.device("cpu"), sampled=False)
    assert history["sampled"] is False
    assert history["fanout"] is None
    assert len(history["train_loss"]) <= 3
