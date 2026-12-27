"""B4E encoders end to end on tiny synthetic inputs (CPU): training, export, resume guards."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.eth_phish import encoders as enc
from src.eth_phish import inputs as inp
from src.provenance import sha256

SPLITS = ("train", "val", "test")
TINY = {
    "temporal": {**enc.CONFIG["temporal"], "hidden_size": 8, "output_dim": 8, "mlp_hidden_dims": [8],
                 "batch_size": 16, "max_epochs": 2, "patience": 2},
    "semantic": {**enc.CONFIG["semantic"], "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                 "intermediate_size": 32, "mlm_epochs": 1, "mlm_batch_size": 16, "cls_projection_dim": 8,
                 "mlp_hidden_dims": [8], "batch_size": 16, "max_epochs": 2, "patience": 2},
    "structural": {**enc.CONFIG["structural"], "hidden": 8, "fanout": [3, 2], "batch_size": 16,
                   "mlp_hidden_dims": [8], "max_epochs": 2, "patience": 2},
}


@pytest.fixture
def inputs_dir(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "inputs"
    for sub in ("temporal", "semantic", "graph"):
        (root / sub).mkdir(parents=True)
    rows, ids = [], 0
    for split, cut in zip(SPLITS, (1000, 2000, 3000)):
        n = 40
        labels = np.zeros(n, dtype=np.int8)
        labels[:5] = 1
        account_ids = np.arange(ids, ids + n)
        ids += n
        lengths = rng.integers(1, 6, n)
        seq = rng.normal(size=(n, inp.MAX_EVENTS, len(inp.FEATURE_NAMES))).astype(np.float32)
        seq[np.arange(inp.MAX_EVENTS)[None, :] >= lengths[:, None]] = 0
        seq[labels == 1, :, 1] += 2.0                      # some signal in log_value
        np.savez_compressed(root / "temporal" / f"{split}_sequences.npz", sequences=seq, lengths=lengths,
                            labels=labels.astype(np.float32), account_ids=account_ids)
        words = ["[TXN] DIR_IN AMT_LOW CALL_PLAIN TIME_MORNING DAY_WEEKDAY GAP_FIRST",
                 "[TXN] DIR_OUT AMT_ZERO CALL_TOKEN TIME_EVENING DAY_WEEKEND GAP_HOUR"]
        tokens = ["[CLS] " + " ".join(words[int(lab)] for _ in range(k)) + " [SEP]" for lab, k in zip(labels, lengths)]
        pd.DataFrame({"account_id": account_ids, "tokens": tokens, "n_tokens": [t.count(" ") + 1 for t in tokens],
                      "label": labels}).to_parquet(root / "semantic" / f"{split}_tokenized.parquet", index=False)
        rows.append(pd.DataFrame({"account_id": account_ids, "label": labels, "split": split,
                                  "first": cut - 500, "cut": cut}))
    pd.concat(rows).to_parquet(root / "accounts.parquet", index=False)
    np.savez(root / "temporal" / "scaler.npz", mean=np.zeros(len(inp.FEATURE_NAMES), np.float32),
             std=np.ones(len(inp.FEATURE_NAMES), np.float32), binary=np.zeros(len(inp.FEATURE_NAMES), bool))
    (root / "semantic" / "tokenizer_config.json").write_text(json.dumps({"vocab": list(inp.VOCAB)}))
    m = 600
    src, dst = rng.integers(0, 160, m), rng.integers(0, 160, m)
    ts = np.sort(rng.integers(0, 3000, m))
    attr = rng.random((m, 10)).astype(np.float16)
    np.savez_compressed(root / "graph" / "edges.npz", src=src.astype(np.int32), dst=dst.astype(np.int32),
                        timestamp=ts.astype(np.int64), edge_attr=attr)
    files = {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob("*") if p.is_file()}
    (root / "inputs.json").write_text(json.dumps({"files": files}))
    return root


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
    directory = enc.run_dir(scope, view, 42)
    data = np.load(directory / "embeddings.npz")
    for split in SPLITS:
        assert data[f"{split}_embeddings"].shape[0] == len(data[f"{split}_account_ids"]) == 40
        assert np.isfinite(data[f"{split}_embeddings"]).all()
    result = json.loads((directory / "results.json").read_text())
    assert result["metrics"]["val"]["ap"] == pytest.approx(result["best_val_ap"])
    assert not (directory / "checkpoint.pt").exists()
    # A completed run is skipped; a changed configuration is refused instead of silently reused.
    assert trainer(42, inputs_dir=inputs_dir, scope=scope, config=TINY[view], log=lambda m: None) is None
    changed = {**TINY[view], "max_epochs": 3}
    with pytest.raises(RuntimeError):
        trainer(42, inputs_dir=inputs_dir, scope=scope, config=changed, log=lambda m: None)


def test_temporal_rescoring_is_strict(inputs_dir, tmp_path, monkeypatch):
    """The deterministic views must reproduce the selected validation AP at export."""
    scope = tmp_path / "scope"
    real = enc.finish

    def tampered(directory, ident, exports, stopper, history, recomputed, strict, extra=None):
        return real(directory, ident, exports, stopper, history, 1.0 - np.asarray(recomputed), strict, extra)
    monkeypatch.setattr(enc, "finish", tampered)
    with pytest.raises(RuntimeError, match="Re-scored validation AP"):
        enc.train_temporal(42, inputs_dir=inputs_dir, scope=scope, config=TINY["temporal"],
                           device=torch.device("cpu"), log=lambda m: None)


def test_backup_command_must_be_an_argument_list(monkeypatch):
    monkeypatch.setenv("TRIE_BACKUP_CMD", "rm -rf /")
    with pytest.raises(ValueError):
        enc.Backup()
    monkeypatch.setenv("TRIE_BACKUP_CMD", json.dumps(["python", "-c", "pass"]))
    assert enc.Backup().command == ["python", "-c", "pass"]


def test_node_features_use_only_the_snapshot_edges():
    src, dst = np.array([0, 0, 1]), np.array([1, 2, 2])
    ts = np.array([0, 86400, 2 * 86400])
    attr = np.zeros((3, 10), np.float32)
    attr[:, 0] = np.log1p([1.0, 2.0, 3.0])
    attr[0, 1] = 1.0                                       # first edge zero-valued (flag only)
    attr[:, 2] = [1, 0, 1]                                 # call_plain
    x = enc.node_features(src, dst, ts, attr, num_nodes=4)
    names = enc.NODE_FEATURES
    assert x[0, names.index("log_out_degree")] == pytest.approx(np.log1p(2))
    assert x[2, names.index("log_in_value")] == pytest.approx(np.log1p(5.0))
    assert x[0, names.index("out_zero_share")] == pytest.approx(0.5)
    assert x[0, names.index("out_call_share")] == pytest.approx(0.5)
    assert x[1, names.index("log_active_days")] == pytest.approx(np.log1p(2.0))
    assert not x[3].any()                                  # isolated node


def test_length_batches_cover_every_row_once():
    lengths = [5, 1, 3, 9, 2, 2, 7]
    batches = enc.length_batches(lengths, 3, np.random.default_rng(0))
    assert sorted(np.concatenate(batches).tolist()) == list(range(7))


def test_an_interrupted_run_resumes_after_its_last_checkpointed_epoch(inputs_dir, tmp_path, monkeypatch):
    """A runtime lost during epoch 3 leaves epoch 2's checkpoint; the rerun continues from epoch 3
    with the saved model, optimiser and early-stopping state, and the history stays contiguous."""
    scope = tmp_path / "scope"
    cfg = {**TINY["temporal"], "max_epochs": 4, "patience": 10}
    real = enc.M.average_precision
    calls = {"n": 0}

    def disconnect_in_epoch_3(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:                                # validation of epoch 3
            raise KeyboardInterrupt("runtime disconnected")
        return real(*args, **kwargs)

    monkeypatch.setattr(enc.M, "average_precision", disconnect_in_epoch_3)
    with pytest.raises(KeyboardInterrupt):
        enc.train_temporal(42, inputs_dir=inputs_dir, scope=scope, config=cfg, device=torch.device("cpu"),
                           log=lambda m: None)
    directory = enc.run_dir(scope, "temporal", 42)
    assert torch.load(directory / "checkpoint.pt", weights_only=True)["epoch"] == 2
    assert not (directory / "results.json").exists()
    monkeypatch.setattr(enc.M, "average_precision", real)
    logs = []
    enc.train_temporal(42, inputs_dir=inputs_dir, scope=scope, config=cfg, device=torch.device("cpu"),
                       log=logs.append)
    assert any("resumed after epoch 2" in m for m in logs)
    history = json.loads((directory / "results.json").read_text())["history"]
    assert [h["epoch"] for h in history] == [1, 2, 3, 4]


def test_random_batches_spread_positives_even_when_labels_are_sorted():
    """Amendment 1: v1's length-sorted batches put whole batches of phishers together (the token
    table lists phishers first). Random batches must cover every row once and mix the classes."""
    n, batch = 10_000, 128
    labels = np.zeros(n, dtype=int)
    labels[:100] = 1                                       # positives first, as in the token table
    batches = enc.random_batches(n, batch, seed=42, epoch=1)
    assert sorted(np.concatenate(batches).tolist()) == list(range(n))
    assert max(labels[b].sum() for b in batches) <= 10     # sorted order would put 100 in one batch
    again = enc.random_batches(n, batch, seed=42, epoch=1)
    assert all(np.array_equal(a, b) for a, b in zip(batches, again))      # a resumed epoch draws the same
    assert not np.array_equal(batches[0], enc.random_batches(n, batch, seed=42, epoch=2)[0])


def test_mlm_pretraining_calls_the_backup_hook_after_every_epoch(tmp_path):
    from src.semantic_encoder.models.bert_scratch_model import pretrain_mlm_scratch
    texts = ["[CLS] [TXN] DIR_IN AMT_LOW CALL_PLAIN TIME_MORNING DAY_WEEKDAY GAP_FIRST [SEP]"] * 32
    cfg = {**TINY["semantic"], "mlm_epochs": 2}
    calls = []
    pretrain_mlm_scratch(texts, tmp_path / "backbone", cfg, seed=42, device=torch.device("cpu"),
                         checkpoint_path=tmp_path / "ckpt", vocab=list(inp.VOCAB), on_epoch_end=calls.append)
    assert calls == [1, 2] and (tmp_path / "backbone" / "config.json").exists()


def test_backup_prints_one_line_and_raises_on_failure(monkeypatch, capsys):
    import sys
    ok = [sys.executable, "-c", "print('Backup complete: owner/repo@' + 'a' * 40)"]
    monkeypatch.setenv("TRIE_BACKUP_CMD", json.dumps(ok))
    enc.Backup().maybe(force=True)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and "backed up (aaaaaaaaaaaa" in out[0]
    monkeypatch.setenv("TRIE_BACKUP_CMD", json.dumps([sys.executable, "-c", "import sys; sys.exit(3)"]))
    import subprocess
    with pytest.raises(subprocess.CalledProcessError):
        enc.Backup().maybe(force=True)
