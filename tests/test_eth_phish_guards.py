"""B4E pipeline end to end on synthetic raw files (raw -> index -> inputs) and every guard firing."""
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.eth_phish import baselines as bl
from src.eth_phish import encoders as enc
from src.eth_phish import fusion as fu
from src.eth_phish import inputs as inp
from src.eth_phish import metrics as M
from src.eth_phish import prepare, raw
from src.provenance import sha256

SCHEMA = pa.schema([("subject", pa.string()), ("label", pa.int8()), ("block_number", pa.int64()), ("tx_index", pa.int32()),
                    ("from_address", pa.string()), ("to_address", pa.string()), ("value_eth", pa.float64()),
                    ("gas", pa.int64()), ("gas_price_gwei", pa.float64()), ("method_id", pa.string()),
                    ("input_len", pa.int32()), ("timestamp", pa.int64()), ("tx_type", pa.int8()), ("nonce", pa.int64())])


def _rows():
    """4 phishers then 8 normal accounts; account k starts at 1000 + 100k with 2 receipts then 2 sends.
    One transaction, P0 -> N0 at t=1500, sits in both phisher_out and normal_in."""
    files = {name: [] for name in raw.FILES}
    block = [0]

    def tx(src, dst, t, value, method="0x"):
        block[0] += 1
        return {"block_number": block[0], "tx_index": 0, "from_address": src, "to_address": dst, "value_eth": value,
                "gas": 21000, "gas_price_gwei": 1.0, "method_id": method, "input_len": 0, "timestamp": t,
                "tx_type": 0, "nonce": 0}

    names = [f"P{i}" for i in range(4)] + [f"N{i}" for i in range(8)]
    for k, acct in enumerate(names):
        kind, base = ("phisher" if acct[0] == "P" else "normal"), 1000 + 100 * k
        label = int(kind == "phisher")
        for j in range(2):
            files[f"{kind}_in"].append({**tx(f"C{k}{j}", acct, base + 10 * j, 1.0 + label), "subject": acct, "label": label})
        for j in range(2):
            method = "0xa9059cbb" if (kind == "normal" and j == 1) else "0x"
            files[f"{kind}_out"].append({**tx(acct, f"D{k}{j}", base + 20 + 10 * j, 0.5, method), "subject": acct,
                                         "label": label})
    shared = tx("P0", "N0", 1500, 3.0)
    files["phisher_out"].append({**shared, "subject": "P0", "label": 1})
    files["normal_in"].append({**shared, "subject": "N0", "label": 0})
    return files


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    raw_dir, data = tmp_path / "raw", tmp_path / "eth"
    raw_dir.mkdir()
    for name, rows in _rows().items():
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), raw_dir / f"{name}.parquet")
    (raw_dir / "manifest.json").write_text("{}")
    monkeypatch.setattr(prepare, "RAW_DIR", raw_dir)
    monkeypatch.setattr(prepare, "OUT_DIR", data)
    monkeypatch.setattr(inp, "DATA", data)
    monkeypatch.setattr(inp, "OUT", data / "v1")
    return raw_dir, data


def test_raw_convert_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(raw, "OUTPUT_DIR", tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(FileExistsError, match="--overwrite"):
        raw.convert()


def test_index_deduplicates_on_block_and_index(pipeline):
    raw_dir, data = pipeline
    record = prepare.index()
    assert (record["transactions"], record["duplicate_rows"], record["phishers"], record["normals"]) == (49, 1, 4, 8)
    labelled = pd.read_parquet(data / "labelled.parquet").set_index("id")
    addresses = pd.read_parquet(data / "addresses.parquet")
    p0 = int(addresses.index[addresses.address == "P0"][0])
    assert labelled.loc[p0, "rows_own"] == 5 and labelled.loc[p0, "rows_table"] == 5 and labelled.loc[p0, "label"] == 1
    assert addresses["label"].value_counts().to_dict() == {-1: 48, 0: 8, 1: 4}
    names = json.loads((data / "method_ids.json").read_text())["names"]
    assert names[0] == "0x" and "0xa9059cbb" in names
    with pytest.raises(FileExistsError, match="--overwrite"):
        prepare.index()


def test_index_refuses_conflicting_duplicates_and_doubly_labelled_accounts(pipeline):
    raw_dir, _ = pipeline
    t = pq.read_table(raw_dir / "normal_in.parquet").to_pandas()
    original = t.copy()
    t.loc[t.subject == "N0", "value_eth"] = 99.0          # the shared row now disagrees with phisher_out
    pq.write_table(pa.Table.from_pandas(t, schema=SCHEMA, preserve_index=False), raw_dir / "normal_in.parquet")
    with pytest.raises(ValueError, match="disagree"):
        prepare.index(overwrite=True)
    t = original.copy()
    t.loc[t.index[0], "subject"] = "P1"                    # a phisher appears as a normal subject too
    pq.write_table(pa.Table.from_pandas(t, schema=SCHEMA, preserve_index=False), raw_dir / "normal_in.parquet")
    with pytest.raises(ValueError, match="labelled both"):
        prepare.index(overwrite=True)


def test_inputs_build_cuts_histories_and_guards_its_files(pipeline):
    _, data = pipeline
    prepare.index()
    inp.build()
    accounts = pd.read_parquet(data / "v1/accounts.parquet")
    assert accounts.groupby("split").size().to_dict() == {"train": 7, "val": 2, "test": 3}
    cuts = accounts.groupby("split")["cut"].first().to_dict()
    assert (cuts["train"], cuts["val"]) == (1600, 1800)
    seq = np.load(data / "v1/temporal/train_sequences.npz")
    lengths = dict(zip(seq["account_ids"].tolist(), seq["lengths"].tolist()))
    addresses = pd.read_parquet(data / "addresses.parquet")
    idx = {a: int(i) for i, a in enumerate(addresses.address)}
    assert lengths[idx["P0"]] == 5                         # 4 own events plus the shared send, all before 1600
    assert lengths[idx["N2"]] == 1                         # starts at 1600: later events are after its cut
    tokens = pd.read_parquet(data / "v1/semantic/train_tokenized.parquet").set_index("account_id")
    assert all(tokens.loc[a, "n_tokens"] == 2 + inp.TOKENS_PER_EVENT * n for a, n in lengths.items())
    edges = np.load(data / "v1/graph/edges.npz")
    assert len(edges["src"]) == 49 and bool(np.all(np.diff(edges["timestamp"]) >= 0))
    inp.verify()
    with pytest.raises(FileExistsError, match="--overwrite"):
        inp.build()
    (data / "v1/split_config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="changed since build"):
        inp.verify()
    pd.read_parquet(data / "transactions.parquet").iloc[:-1].to_parquet(data / "transactions.parquet", index=False)
    with pytest.raises(RuntimeError, match="changed since prepare.py indexed it"):
        inp.build(overwrite=True)


def _aggregates(root, rng):
    rows = []
    for split, n in (("train", 300), ("val", 120), ("test", 120)):
        label = (np.arange(n) % 10 == 0).astype(int)
        frame = pd.DataFrame({"account_id": np.arange(n) + {"train": 0, "val": 1000, "test": 2000}[split],
                              "split": split, "label": label})
        for c in ("n", "logv_mean", "w30_n", "w30_logv_mean"):
            frame[c] = rng.normal(size=n) + 2 * label
        rows.append(frame)
    root.mkdir(parents=True)
    pd.concat(rows).to_parquet(root / "aggregates.parquet", index=False)
    (root / "inputs.json").write_text(json.dumps({"files": {"aggregates.parquet": sha256(root / "aggregates.parquet")}}))


def test_baselines_grid_scores_validation_only_and_runs_skip_completed(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    _aggregates(tmp_path / "in", rng)
    monkeypatch.setattr(bl, "INPUTS", tmp_path / "in")
    monkeypatch.setattr(bl, "OUT", tmp_path / "out")
    monkeypatch.setattr(bl, "GRID", {"max_depth": (2, 3), "learning_rate": (0.1,), "min_child_weight": (1,)})
    monkeypatch.setattr(bl, "SEEDS", (42,))
    monkeypatch.setattr(bl, "XGB_FIXED", {**bl.XGB_FIXED, "n_estimators": 30, "early_stopping_rounds": 5})
    parts, full, w30, _ = bl.load()
    assert full == ["n", "logv_mean"] and w30 == ["w30_n", "w30_logv_mean"]
    _, scores = bl.fit_xgb(parts, full, {"max_depth": 2, "learning_rate": 0.1, "min_child_weight": 1}, 42, score=("val",))
    assert set(scores) == {"val"}                          # the grid's fits never score test
    with pytest.raises(RuntimeError, match="without torch"):
        bl.run()                                           # this test process has torch loaded
    bl.run(allow_torch=True)
    for name in ("xgb_full", "xgb_w30", "rf", "lr"):
        m = json.loads((tmp_path / "out" / name / "seed_42" / "metrics.json").read_text())
        assert set(m) >= {"val", "test"} and m["val"]["ap"] > 0.1
        pred = np.load(tmp_path / "out" / name / "seed_42" / "predictions.npz")
        for split in ("val", "test"):                      # saved scores reproduce the recorded metrics exactly
            assert pred[f"{split}_scores"].dtype == np.float64
            assert M.average_precision(pred[f"{split}_labels"], pred[f"{split}_scores"]) == m[split]["ap"]
    assert json.loads((tmp_path / "out/config.json").read_text())["environment"]["torch_loaded"] is True
    stamp = (tmp_path / "out/rf/seed_42/predictions.npz").stat().st_mtime_ns
    bl.run(allow_torch=True)
    assert (tmp_path / "out/rf/seed_42/predictions.npz").stat().st_mtime_ns == stamp   # skipped, not retrained
    pd.read_parquet(tmp_path / "in/aggregates.parquet").iloc[:-1].to_parquet(tmp_path / "in/aggregates.parquet", index=False)
    with pytest.raises(RuntimeError, match="aggregates.parquet changed"):
        bl.load()


def _finished_run(scope, view, seed):
    directory = enc.run_dir(scope, view, seed)
    directory.mkdir(parents=True)
    arrays = {}
    for split in ("train", "val", "test"):
        arrays.update({f"{split}_account_ids": np.arange(4), f"{split}_embeddings": np.ones((4, 2), np.float32),
                       f"{split}_probs": np.array([0.1, 0.9, 0.2, 0.8], np.float32), f"{split}_labels": np.array([0, 1, 0, 1], np.int8)})
    np.savez_compressed(directory / "embeddings.npz", **arrays)
    return directory


def test_tampered_embeddings_are_refused_by_encoders_and_fusion(tmp_path):
    ident = {"view": "temporal"}
    directory = _finished_run(tmp_path, "temporal", 42)
    (directory / "results.json").write_text(json.dumps({"identity": ident, "embeddings_sha256": "0" * 64,
                                                        "metrics": {}}))
    with pytest.raises(RuntimeError, match="does not match its results.json"):
        enc.completed(tmp_path, "temporal", 42, ident)
    with pytest.raises(RuntimeError, match="does not match results.json"):
        fu.load_view(tmp_path, "temporal", 42)


def test_finish_refuses_validation_predictions_from_another_epoch(tmp_path):
    np.savez(tmp_path / "best_val.npz", embeddings=np.ones((4, 2)), probs=np.array([0.1, 0.9, 0.2, 0.8]), ap=np.float64(0.5))
    exports = {s: (np.arange(4), np.ones((4, 2)), np.array([0.1, 0.9, 0.2, 0.8]), np.array([0, 1, 0, 1]))
               for s in ("train", "val", "test")}
    with pytest.raises(RuntimeError, match="does not belong to the selected epoch"):
        enc.finish(tmp_path, {}, exports, enc.EarlyStopping(5, best_ap=0.7), [], exports["val"][2], strict=True)


def test_encoders_verify_refuses_changed_inputs(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x")
    (tmp_path / "inputs.json").write_text(json.dumps({"files": {"a.bin": sha256(tmp_path / "a.bin")}}))
    enc.verify(tmp_path)
    (tmp_path / "a.bin").write_bytes(b"y")
    with pytest.raises(RuntimeError, match="Inputs differ"):
        enc.verify(tmp_path)


def test_alert_metrics_values_and_guards():
    y = np.array([1, 0, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    m = M.alert_metrics(y, s)
    assert m["ap"] == pytest.approx((1 / 1 + 2 / 3) / 2) and m["positives"] == 2 and m["prevalence"] == pytest.approx(1 / 3)
    assert m["p_at_100"] == pytest.approx(2 / 100) and m["r_at_100"] == 1.0
    with pytest.raises(ValueError, match="differ in length"):
        M.alert_metrics(y, s[:-1])
    with pytest.raises(ValueError, match="Both classes"):
        M.alert_metrics(np.zeros(6), s)
    assert M.top_k([0.5, 0.9, 0.5], 2).tolist() == [1, 0]  # ties keep table order
