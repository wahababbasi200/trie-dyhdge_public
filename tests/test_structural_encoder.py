"""Tests for the structural encoder: graph builder leakage/determinism and
GATv2 model contracts. Everything runs on CPU with synthetic graphs."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.structural_encoder.data.graph_builder import (
    NODE_FEATURE_NAMES,
    EdgeTable,
    FeatureSpec,
    build_all_snapshots,
    build_snapshot,
    fit_categories,
    split_boundaries,
)
from src.structural_encoder.models.gat_model import (
    GATClassifier,
    GATEncoder,
    load_model,
    save_model,
)
from src.structural_encoder.training.train import evaluate_gat, train_gat


# ── Synthetic dataset ────────────────────────────────────────────────────────

def _edge_table() -> EdgeTable:
    """Small directed multigraph over three temporal windows.

    Window boundaries: train t<=10, val t<=20, test t<=30. Type 'T3' first
    appears after the train boundary, so it must NOT get a one-hot column.
    """
    rows = [
        # src, dst, t, amount, type              — train window
        ("s1", "rA", 1, 100.0, "T1"),
        ("s2", "rA", 2, 300.0, "T1"),
        ("s2", "rA", 3, 50.0, "T2"),   # rA: 3 in-edges, 2 unique senders
        ("s3", "rB", 5, 900.0, "T2"),
        ("s1", "rB", 10, 700.0, "T1"),
        ("s4", "rC", 9, 20.0, "T1"),
        # val window
        ("s5", "rD", 12, 400.0, "T3"),
        ("s6", "rD", 15, 800.0, "T1"),
        ("s1", "rE", 20, 60.0, "T2"),
        # test window
        ("s7", "rF", 22, 5000.0, "T1"),
        ("s8", "rG", 25, 10.0, "T3"),
        ("s8", "rG", 30, 15.0, "T2"),
    ]
    frame = pd.DataFrame(rows, columns=["src", "dst", "t", "amount", "type"])
    frame["t"] = frame["t"].astype(np.int64)
    frame["hour"] = frame["t"] % 24
    frame["dow"] = (frame["t"] // 24) % 7
    return EdgeTable(frame=frame, numeric_cols=("amount",),
                     cyclical_cols={"hour": 24, "dow": 7},
                     categorical_cols=("type",))


def _split_accounts():
    def table(ids, labels, last_steps):
        return pd.DataFrame(
            {"is_fraud_receiver": labels, "last_step": last_steps},
            index=pd.Index(ids, name="account_id"))
    return {
        "train": table(["rA", "rB", "rC"], [1, 0, 0], [3, 10, 9]),
        "val": table(["rD", "rE"], [1, 0], [15, 20]),
        "test": table(["rF", "rG"], [0, 1], [22, 30]),
    }


@pytest.fixture()
def snapshots():
    return build_all_snapshots(_edge_table(), _split_accounts())


# ── Split boundaries and leakage ─────────────────────────────────────────────

def test_boundaries_come_from_canonical_last_step():
    assert split_boundaries(_split_accounts()) == {"train": 10, "val": 20, "test": 30}


def test_non_monotone_boundaries_are_rejected():
    accounts = _split_accounts()
    accounts["val"] = accounts["val"].assign(last_step=[5, 6])
    with pytest.raises(ValueError, match="not monotone"):
        split_boundaries(accounts)


def test_explicit_window_end_overrides_last_activity():
    """The IBM-AML window-instance design: an account's own last activity is
    NOT the split boundary, so the table declares the window end."""
    accounts = _split_accounts()
    for split, end in (("train", 10), ("val", 20), ("test", 30)):
        accounts[split] = accounts[split].assign(
            window_end=np.int64(end),
            last_step=1)  # deliberately wrong; window_end must win
    assert split_boundaries(accounts) == {"train": 10, "val": 20, "test": 30}


def test_window_end_must_be_unique_within_a_split():
    accounts = _split_accounts()
    accounts["train"] = accounts["train"].assign(window_end=[10, 10, 11])
    accounts["val"] = accounts["val"].assign(window_end=20)
    accounts["test"] = accounts["test"].assign(window_end=30)
    with pytest.raises(ValueError, match="window_end values"):
        split_boundaries(accounts)


def test_no_edge_after_the_split_boundary(snapshots):
    frame = _edge_table().frame
    for split, boundary in (("train", 10), ("val", 20), ("test", 30)):
        snap = snapshots[split]
        assert snap.boundary == boundary
        assert snap.edge_index.shape[1] == int((frame["t"] <= boundary).sum())


def test_future_accounts_are_absent_from_earlier_snapshots(snapshots):
    assert "rF" not in snapshots["train"].node_ids
    assert "rF" not in snapshots["val"].node_ids
    assert "rF" in snapshots["test"].node_ids


def test_categorical_vocabulary_is_fitted_on_train_only(snapshots):
    categories = fit_categories(_edge_table(), train_boundary=10)
    assert categories == {"type": ["T1", "T2"]}
    # T3 (first seen at t=12) has no column; the T3 edges one-hot to all-zeros.
    names = snapshots["test"].edge_feature_names
    assert "type=T1" in names and "type=T2" in names and "type=T3" not in names


# ── Node features and labels ─────────────────────────────────────────────────

def test_node_features_match_hand_computation():
    accounts = _split_accounts()
    table = _edge_table()
    categories = fit_categories(table, 10)
    raw = build_snapshot(table, "train", 10, accounts["train"], categories)

    i = {name: k for k, name in enumerate(NODE_FEATURE_NAMES)}
    rA = raw.x[list(raw.node_ids).index("rA")]
    assert rA[i["in_degree"]] == 3
    assert rA[i["out_degree"]] == 0
    assert rA[i["in_amount_total"]] == pytest.approx(np.log1p(450.0))
    assert rA[i["in_amount_mean"]] == pytest.approx(np.log1p(150.0))
    assert rA[i["unique_in_counterparties"]] == 2
    assert rA[i["active_span"]] == 2       # t 1..3
    assert rA[i["recency"]] == 7           # boundary 10 - last seen 3

    s2 = raw.x[list(raw.node_ids).index("s2")]
    assert s2[i["out_degree"]] == 2
    assert s2[i["unique_out_counterparties"]] == 1
    assert s2[i["in_degree"]] == 0


def test_labels_align_with_canonical_accounts(snapshots):
    for split, table in _split_accounts().items():
        snap = snapshots[split]
        assert list(snap.labeled_account_ids) == list(table.index)
        assert np.array_equal(snap.y.numpy(), table["is_fraud_receiver"].to_numpy())
        recovered = snap.node_ids[snap.labeled_index.numpy()]
        assert list(recovered) == list(table.index)


def test_scaling_statistics_come_from_train_only(snapshots):
    x = snapshots["train"].x.numpy()
    assert np.allclose(x.mean(axis=0), 0.0, atol=1e-5)
    # val/test are scaled with TRAIN statistics, so they are generally not
    # zero-mean under their own distribution.
    assert not np.allclose(snapshots["test"].x.numpy().mean(axis=0), 0.0, atol=1e-5)


def test_build_is_deterministic():
    a = build_all_snapshots(_edge_table(), _split_accounts())
    b = build_all_snapshots(_edge_table(), _split_accounts())
    for split in ("train", "val", "test"):
        assert np.array_equal(a[split].node_ids, b[split].node_ids)
        assert torch.equal(a[split].x, b[split].x)
        assert torch.equal(a[split].edge_index, b[split].edge_index)
        assert torch.equal(a[split].edge_attr, b[split].edge_attr)


def test_feature_spec_dimensionality(snapshots):
    expected = ["log_amount", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                "t_relative", "type=T1", "type=T2"]
    for split in ("train", "val", "test"):
        assert snapshots[split].x.shape[1] == len(NODE_FEATURE_NAMES)
        assert snapshots[split].edge_attr.shape[1] == len(expected)
        assert snapshots[split].edge_feature_names == expected


# ── Model contracts ──────────────────────────────────────────────────────────

def _tiny_model(**overrides):
    kwargs = dict(node_dim=10, edge_dim=8, hidden_size=8, heads=2,
                  output_dim=8, gat_dropout=0.0, mlp_hidden_dims=(8,),
                  mlp_dropout=0.0)
    kwargs.update(overrides)
    return GATClassifier(**kwargs)


def test_forward_and_embedding_shapes(snapshots):
    torch.manual_seed(0)
    snap = snapshots["train"]
    model = _tiny_model()
    logits = model(snap.x, snap.edge_index, snap.edge_attr)
    assert logits.shape == (snap.num_nodes,)
    emb = model.get_embedding(snap.x, snap.edge_index, snap.edge_attr)
    assert emb.shape == (snap.num_nodes, 8)


def test_backward_pass_reaches_all_parameters(snapshots):
    torch.manual_seed(0)
    snap = snapshots["train"]
    model = _tiny_model()
    loss = model(snap.x, snap.edge_index, snap.edge_attr)[snap.labeled_index].sum()
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"No gradient for: {missing}"


def test_real_self_loops_are_preserved_by_default():
    """PyG implements add_self_loops as remove_self_loops() + add_self_loops(),
    which would DELETE genuine self-transactions and overwrite their edge
    features with a constant. IBM-AML has 591,212 of them (11.64% of edges)."""
    torch.manual_seed(0)
    model = _tiny_model()
    assert model.encoder.conv1.add_self_loops is False
    assert model.encoder.conv2.add_self_loops is False

    # two nodes, one real self-loop on node 0 carrying a distinctive attribute
    x = torch.randn(2, 10)
    edge_index = torch.tensor([[0, 1], [0, 0]])
    attr_a = torch.zeros(2, 8)
    attr_b = attr_a.clone()
    attr_b[0] = 5.0            # change only the self-loop's features
    model.eval()
    with torch.no_grad():
        out_a = model(x, edge_index, attr_a)
        out_b = model(x, edge_index, attr_b)
    # if the self-loop were stripped and replaced, its attributes could not matter
    assert not torch.allclose(out_a, out_b)


def test_node_features_reach_the_nodes_own_representation():
    """Regression for a fatal interaction. With add_self_loops=False a node
    does not attend to itself, so without a residual skip its own features
    never enter its own representation — only its neighbours' do. Measured on
    IBM-AML the encoder scored ~1x the base rate while a RandomForest on the
    very same node features scored 7.75x; adding the skip took it to 7.25x.

    An isolated node is the cleanest probe: it has no neighbours at all, so any
    dependence on its features must come through the skip.
    """
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()
    # node 1 is isolated; the only edge is 0 -> 0
    edge_index = torch.tensor([[0], [0]])
    edge_attr = torch.zeros(1, 8)
    x_a = torch.zeros(2, 10)
    x_b = x_a.clone()
    x_b[1] = 3.0                      # change only the isolated node's features
    with torch.no_grad():
        out_a = model(x_a, edge_index, edge_attr)
        out_b = model(x_b, edge_index, edge_attr)
    assert not torch.isclose(out_a[1], out_b[1]), \
        "an isolated node's own features must still reach its representation"


def test_encoder_exposes_skip_projections():
    model = _tiny_model()
    assert isinstance(model.encoder.skip1, torch.nn.Linear)
    assert isinstance(model.encoder.skip2, torch.nn.Linear)
    assert model.encoder.skip1.in_features == model.encoder.node_dim
    assert model.encoder.skip2.out_features == model.encoder.output_dim


def test_self_loops_can_be_added_explicitly():
    model = _tiny_model(add_self_loops=True)
    assert model.encoder.conv1.add_self_loops is True
    assert model.hparams["add_self_loops"] is True


def test_hidden_size_must_divide_heads():
    with pytest.raises(ValueError, match="divisible"):
        GATEncoder(node_dim=10, edge_dim=8, hidden_size=10, heads=4)


def test_save_load_roundtrip(tmp_path, snapshots):
    torch.manual_seed(0)
    snap = snapshots["val"]
    model = _tiny_model()
    model.eval()
    path = tmp_path / "gat.pt"
    save_model(model, str(path))
    restored = load_model(str(path))
    with torch.no_grad():
        a = model(snap.x, snap.edge_index, snap.edge_attr)
        b = restored(snap.x, snap.edge_index, snap.edge_attr)
    assert torch.equal(a, b)


# ── Training loop ────────────────────────────────────────────────────────────

def _tiny_cfg():
    return {"models": {
        "gat": {"hidden_size": 8, "heads": 2, "output_dim": 8,
                "dropout": 0.0, "lr": 1e-2, "max_epochs": 4},
        "downstream_mlp": {"hidden_dims": [8], "dropout": 0.0},
        "training": {"early_stopping_patience": 10},
    }}


def test_train_gat_runs_and_selects_on_val(snapshots):
    model, history = train_gat(snapshots, _tiny_cfg(), seed=42,
                               device=torch.device("cpu"))
    assert len(history["train_loss"]) <= 4
    assert history["best_epoch"] >= 1
    assert history["best_val_pr_auc"] == max(history["val_pr_auc"])

    val = evaluate_gat(model, snapshots["val"], torch.device("cpu"), split_name="val")
    test = evaluate_gat(model, snapshots["test"], torch.device("cpu"),
                        threshold=val["val_threshold"], split_name="test")
    assert 0.0 <= val["val_pr_auc"] <= 1.0
    assert test["test_threshold"] == val["val_threshold"]


def test_train_gat_is_seed_deterministic(snapshots):
    a, ha = train_gat(snapshots, _tiny_cfg(), seed=123, device=torch.device("cpu"))
    b, hb = train_gat(snapshots, _tiny_cfg(), seed=123, device=torch.device("cpu"))
    assert ha["val_pr_auc"] == hb["val_pr_auc"]
    for (ka, pa), (kb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(pa, pb)
