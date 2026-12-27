"""SAML-D encoders end to end on tiny inputs built by the real pipeline (CPU): each view trains,
exports and is skipped when complete; MLM reads period-2 sequences only; the structural view maps
every sample to its own node in the disjoint-union train graph."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from saml_d_synthetic import make_inputs
from src.saml_d import encoders as enc
from src.saml_d import inputs as inp

SPLITS = ("train", "val", "test")
TINY = {
    "temporal": {**enc.CONFIG["temporal"], "hidden_size": 8, "output_dim": 8, "mlp_hidden_dims": [8],
                 "batch_size": 32, "max_epochs": 2, "patience": 2},
    "semantic": {**enc.CONFIG["semantic"], "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                 "intermediate_size": 32, "mlm_epochs": 1, "mlm_batch_size": 32, "cls_projection_dim": 8,
                 "mlp_hidden_dims": [8], "batch_size": 32, "max_epochs": 2, "patience": 2},
    "structural": {**enc.CONFIG["structural"], "hidden": 8, "fanout": [3, 2], "batch_size": 32,
                   "mlp_hidden_dims": [8], "max_epochs": 2, "patience": 2},
}


@pytest.fixture(scope="module")
def inputs_dir(tmp_path_factory):
    return make_inputs(tmp_path_factory.mktemp("saml_d_enc"))[2]


@pytest.fixture(autouse=True)
def single_process_mlm(monkeypatch):
    """Windows cannot pickle the MLM collator into worker processes."""
    from torch.utils.data import DataLoader
    from src.semantic_encoder.models import bert_scratch_model

    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False)
        return DataLoader(*args, **kwargs)
    monkeypatch.setattr(bert_scratch_model, "DataLoader", loader)


@pytest.mark.parametrize("view", enc.VIEWS)
def test_each_view_trains_exports_and_skips_when_complete(view, inputs_dir, tmp_path):
    scope = tmp_path / "scope"
    trainer = enc.TRAINERS[view]
    metrics = trainer(42, inputs_dir=inputs_dir, scope=scope, config=TINY[view], device=torch.device("cpu"),
                      log=lambda m: None)
    assert set(metrics) == set(SPLITS)
    samples = pd.read_parquet(inputs_dir / "samples.parquet")
    data = np.load(enc.run_dir(scope, view, 42) / "embeddings.npz")
    for split in SPLITS:
        expected = samples[samples.split == split].sort_values("sample_id")
        assert np.array_equal(data[f"{split}_account_ids"], expected["sample_id"].to_numpy())
        assert np.array_equal(data[f"{split}_labels"], expected["label"].to_numpy())
        assert np.isfinite(data[f"{split}_embeddings"]).all()
    result = json.loads((enc.run_dir(scope, view, 42) / "results.json").read_text())
    assert result["identity"]["dataset"] == "saml_d"
    assert trainer(42, inputs_dir=inputs_dir, scope=scope, config=TINY[view], log=lambda m: None) is None
    with pytest.raises(RuntimeError, match="different configuration"):
        trainer(42, inputs_dir=inputs_dir, scope=scope, config={**TINY[view], "max_epochs": 3}, log=lambda m: None)


def test_mlm_pretrains_on_period_two_sequences_only(inputs_dir, tmp_path, monkeypatch):
    from src.semantic_encoder.models import bert_scratch_model
    seen = {}
    real = bert_scratch_model.pretrain_mlm_scratch

    def spy(texts, *args, **kwargs):
        seen["n"] = len(texts)
        return real(texts, *args, **kwargs)
    monkeypatch.setattr(bert_scratch_model, "pretrain_mlm_scratch", spy)
    enc.train_semantic(42, inputs_dir=inputs_dir, scope=tmp_path, config=TINY["semantic"],
                       device=torch.device("cpu"), log=lambda m: None)
    samples = pd.read_parquet(inputs_dir / "samples.parquet")
    assert seen["n"] == int((samples.period == 2).sum()) < int((samples.split == "train").sum())


def test_train_graph_is_a_disjoint_union_of_the_two_windows(inputs_dir):
    edges, samples, n, periods = enc.load_graph(inputs_dir)
    assert periods == {"train": (1, 2), "val": (3,), "test": (4,)}
    graph, _ = enc.snapshot(edges, periods["train"], n)
    window = {k: int(((edges["period"] == k - 1) | (edges["period"] == k)).sum()) for k in (1, 2)}
    assert graph.num_nodes == 2 * n and graph.num_edges == 2 * (window[1] + window[2])
    forward = graph.edge_index[:, ~graph.edge_is_reverse]
    first = forward[:, :window[1]]
    assert (first < n).all() and (forward[:, window[1]:] >= n).all()       # copies never touch
    assert graph.edge_attr.shape[1] == len(inp.EDGE_FEATURE_NAMES) + 1     # plus in_label_period
    train = samples[samples.split == "train"].sort_values("sample_id")
    nodes = enc.sample_nodes(train, periods["train"], n)
    assert len(set(nodes)) == len(train)
    assert (nodes[train.period.to_numpy() == 2] >= n).all()


def test_node_features_use_only_the_window_edges():
    src, dst = np.array([0, 0, 1]), np.array([1, 2, 2])
    ts = np.array([0, 86400, 2 * 86400])
    attr = np.zeros((3, len(inp.EDGE_FEATURE_NAMES)), np.float32)
    col = inp.EDGE_FEATURE_NAMES.index
    attr[:, col("log_amount")] = np.log1p([1.0, 2.0, 3.0])
    attr[0, col("cross_border")] = 1.0
    attr[2, col("pay_cash_deposit")] = 1.0
    now = np.array([0, 1, 1])
    x = enc.node_features(src, dst, ts, attr, now, num_nodes=4)
    f = enc.NODE_FEATURES.index
    assert x[0, f("log_out_degree")] == pytest.approx(np.log1p(2))
    assert x[2, f("log_in_amount")] == pytest.approx(np.log1p(5.0))
    assert x[0, f("out_cross_share")] == pytest.approx(0.5)
    assert x[1, f("in_cross_share")] == pytest.approx(1.0)
    assert x[2, f("cash_share")] == pytest.approx(0.5)
    assert x[0, f("now_share")] == pytest.approx(0.5)
    assert x[1, f("log_active_days")] == pytest.approx(np.log1p(2.0))
    assert not x[3].any()


def test_code_hash_covers_the_imported_machinery(monkeypatch, tmp_path):
    before = enc.code_hash()
    fake = tmp_path / "encoders.py"
    fake.write_text("changed")
    monkeypatch.setattr(enc.base, "__file__", str(fake))
    assert enc.code_hash() != before
