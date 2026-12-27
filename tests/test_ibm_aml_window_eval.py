"""Corrected-window evaluator: reproduction gates, resume, fusion and summary.

Uses a synthetic workspace with a real (tiny) BiLSTM and logistic regression,
so the inference path, the reproduction checks and the completion records run
for real. GPU-only models are represented by fabricated predictions.
"""
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

from src.baselines import feature_engineering as fe
from src.baselines.logistic_model import LogisticFraudModel
from src.fusion.train_fusion import ViewScaler
from src.fusion.train_fusion_v3 import _predict, build_model
from src.ibm_aml import sequences as seq
from src.ibm_aml import window_eval as we
from src.provenance import atomic_json, atomic_npz, json_hash, sha256
from src.temporal_encoder.models.bilstm_model import BiLSTMClassifier, save_model

DIM = 8
N_FULL, N_WINDOW, CHANGED = 60, 55, (3, 17, 40)


def _rows(rng, n):
    lengths = rng.integers(1, 31, size=n)
    sequences = rng.normal(size=(n, 30, seq.FEATURE_DIM)).astype(np.float32)
    sequences[np.arange(30)[None, :] >= lengths[:, None]] = 0.0
    return sequences, lengths.astype(np.int64)


def _pin(root, files):
    return {"schema": 1, "window": we.WINDOW, "input_fingerprint": we.FINGERPRINT,
            "files": {rel: {"sha256": sha256(root / rel), "size": (root / rel).stat().st_size}
                      for rel in files}}


def _repin(root, pin, rel):
    pin["files"][rel] = {"sha256": sha256(root / rel), "size": (root / rel).stat().st_size}


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(we, "SEEDS", (42,))
    monkeypatch.setattr(we, "OUTPUT_SCOPE", "results/evaluation_fixture")
    monkeypatch.setattr(fe, "feature_names_for", lambda dataset="paysim": list(seq.FEATURE_NAMES))
    root, rng, files = tmp_path, np.random.default_rng(7), []

    def write_json(rel, value):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        atomic_json(root / rel, value)
        files.append(rel)

    def write_npz(rel, **arrays):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root / rel, **arrays)
        files.append(rel)

    # Canonical test window and the corrected window (a prefix of its accounts).
    ids = np.array([f"acct_{i:03d}" for i in range(N_FULL)])
    y_full = (np.arange(N_FULL) % 6 == 0).astype(np.int8)
    sequences, lengths = _rows(rng, N_FULL)
    write_npz("data/processed/ibm_aml_temporal/test_sequences.npz",
              sequences=sequences, lengths=lengths, labels=y_full.astype(np.float32))
    (root / "data/processed/ibm_aml_temporal/test_account_ids.json").write_text(json.dumps(list(ids)))
    files.append("data/processed/ibm_aml_temporal/test_account_ids.json")
    window_sequences, window_lengths = sequences[:N_WINDOW].copy(), lengths[:N_WINDOW].copy()
    for i in CHANGED:                         # accounts whose history ran into the tail
        window_sequences[i, 0, 0] += 1.0
    y = y_full[:N_WINDOW].copy()
    y[CHANGED[0]] = 1 - y[CHANGED[0]]
    involved = y.copy()
    involved[[1, 2]] = 1
    window = we.EVAL_INPUTS
    write_npz(f"{window}/test_sequences.npz", sequences=window_sequences, lengths=window_lengths,
              labels=y.astype(np.float32))
    (root / f"{window}/test_account_ids.json").write_text(json.dumps(list(ids[:N_WINDOW])))
    files.append(f"{window}/test_account_ids.json")
    labels = pd.DataFrame({"is_fraud_receiver": y, "sent_laundering": (involved > y).astype(np.int8),
                           "is_involved": involved, "last_t": np.arange(N_WINDOW)},
                          index=pd.Index(ids[:N_WINDOW], name="account_id"))
    labels.to_parquet(root / f"{window}/labels.parquet")
    full_involved = y_full.copy()
    full_involved[[1, 2]] = 1
    pd.DataFrame({"is_fraud_receiver": y_full, "sent_laundering": (full_involved > y_full).astype(np.int8),
                  "is_involved": full_involved, "last_t": np.arange(N_FULL),
                  "tail_active": (np.arange(N_FULL) >= N_WINDOW).astype(np.int8)},
                 index=pd.Index(ids, name="account_id")).to_parquet(root / f"{window}/full_window_labels.parquet")
    for name in ("test_accounts.parquet", "test_tokenized.parquet", "test_snapshot.pt"):
        (root / f"{window}/{name}").write_bytes(b"not read by these tests")
    write_json(f"{window}/build_manifest.json", {"window": we.WINDOW, "counts": {"instances": N_WINDOW}})
    files += [f"{window}/{n}" for n in ("labels.parquet", "full_window_labels.parquet",
                                        "test_accounts.parquet", "test_tokenized.parquet", "test_snapshot.pt")]

    # A real BiLSTM with its training record and original export.
    torch.manual_seed(0)
    bilstm = BiLSTMClassifier(input_dim=seq.FEATURE_DIM, hidden_size=4, num_layers=1, output_dim=DIM,
                              mlp_hidden_dims=(8,))
    base = root / we.model_dir("temporal", 42)
    base.mkdir(parents=True)
    save_model(bilstm, str(base / "bilstm_classifier.pt"))
    files.append(f"{we.model_dir('temporal', 42)}/bilstm_classifier.pt")
    write_json(f"{we.model_dir('temporal', 42)}/results.json", {
        "dataset": "ibm_aml", "input_fingerprint": we.FINGERPRINT, "val_threshold": 0.5,
        "training_artifacts": {"bilstm_classifier.pt": sha256(base / "bilstm_classifier.pt")}})
    emb, probs = we._temporal(root, 42, sequences, lengths, torch.device("cpu"))
    write_npz(f"{we.export_dir('temporal', 42)}/test.npz", account_ids=ids, embeddings=emb,
              probs=probs, labels=y_full)

    # A real logistic regression whose recorded test AP is its canonical AP.
    train_x = fe._aggregate_sequences(*_rows(rng, 200), "ibm_aml")
    model = LogisticFraudModel().fit(train_x, (np.arange(200) % 5 == 0).astype(int))
    base = root / we.model_dir("logistic_regression", 42)
    base.mkdir(parents=True)
    model.save(str(base / "logistic_model.joblib"))
    files.append(f"{we.model_dir('logistic_regression', 42)}/logistic_model.joblib")
    from sklearn.metrics import average_precision_score
    recorded = float(average_precision_score(y_full, model.predict_proba(
        fe._aggregate_sequences(sequences, lengths, "ibm_aml"))))
    write_json(f"{we.model_dir('logistic_regression', 42)}/results.json", {
        "dataset": "ibm_aml", "input_fingerprint": we.FINGERPRINT, "val_threshold": 0.5,
        "test_pr_auc": recorded,
        "training_artifacts": {"logistic_model.joblib": sha256(base / "logistic_model.joblib")}})

    # Original exports for the views whose models are fabricated below.
    for view in ("semantic", "structural"):
        write_npz(f"{we.export_dir(view, 42)}/test.npz", account_ids=ids,
                  embeddings=rng.normal(size=(N_FULL, DIM)).astype(np.float32) + y_full[:, None],
                  probs=rng.uniform(size=N_FULL).astype(np.float32), labels=y_full)
    return root, _pin(root, files), {"ids": ids, "labels": labels, "y_full": y_full}


def test_scaler_and_fusion_inference_match_the_training_path():
    rng = np.random.default_rng(1)
    train = [rng.normal(size=(50, DIM)).astype(np.float32) for _ in range(2)]
    train[0][:, 0] = 3.0                                   # a constant dimension
    test = [rng.normal(size=(20, DIM)).astype(np.float32) for _ in range(2)]
    scalers = [ViewScaler(X) for X in train]
    saved = [{"mean": s.mean, "std": s.std} for s in scalers]
    for X, scaler, entry in zip(test, scalers, saved):
        assert np.array_equal(we.apply_saved_scaler(X, entry), scaler(X))
    model = build_model("concat", DIM, 2, [8], 0.3)
    checkpoint = {"state_dict": model.state_dict(), "strategy": "concat", "views": ["semantic", "temporal"],
                  "config": {"hidden_dims": (8,), "dropout": 0.3},
                  "scalers": dict(zip(["semantic", "temporal"], saved))}
    expected = _predict(model, [s(X) for s, X in zip(scalers, test)], torch.device("cpu"))
    assert np.array_equal(we.fusion_probs(checkpoint, ("semantic", "temporal"), test, torch.device("cpu")),
                          expected)


def test_score_reports_primary_and_secondary_metrics():
    labels = np.array([1, 0, 1, 0, 0])
    involved = np.array([1, 1, 1, 0, 0])
    probs = np.array([0.9, 0.8, 0.7, 0.1, 0.2])
    out = we.score(labels, involved, probs, threshold=0.75)
    from sklearn.metrics import average_precision_score
    assert out["ap"] == pytest.approx(average_precision_score(labels, probs))
    assert out["ap_involved"] == pytest.approx(1.0)
    assert out["precision_at_100"] == pytest.approx(2 / 5)
    assert out["median_prob_positive"] == pytest.approx(0.8)
    assert out["precision"] == pytest.approx(0.5) and out["recall"] == pytest.approx(0.5)


def test_reproduction_gate_tolerance():
    ids = np.array(["a", "b", "c", "d"])
    labels = np.array([1, 0, 1, 0])
    probs = np.array([0.9, 0.2, 0.6, 0.1])
    check = we.compare_probs(ids, probs + 5e-5, ids[::-1], probs[::-1], labels)
    assert check["compared"] == 4 and check["max_abs_prob_diff"] < we.PROB_TOLERANCE
    we._require_reproduced(check, "fixture")
    with pytest.raises(RuntimeError, match="did not reproduce"):
        we._require_reproduced(we.compare_probs(ids, probs + 1e-3, ids, probs, labels), "fixture")


def test_temporal_inference_reproduces_then_scores_the_window(workspace, monkeypatch):
    root, pin, meta = workspace
    we.infer("temporal", 42, root, pin, device="cpu")
    directory = root / we.OUTPUT_SCOPE / "models/temporal/seed_42"
    check = json.loads((directory / "reference_check.json").read_text())
    assert check["unchanged"] == N_WINDOW - len(CHANGED) and check["max_abs_prob_diff"] <= 1e-6
    with np.load(directory / "predictions.npz") as data:
        assert list(data["account_ids"]) == list(meta["ids"][:N_WINDOW])
        assert np.array_equal(data["labels"], meta["labels"]["is_fraud_receiver"].to_numpy())
        assert np.array_equal(data["involved"], meta["labels"]["is_involved"].to_numpy())
        assert data["embeddings"].shape == (N_WINDOW, DIM)
    # A completed model is verified and skipped, never recomputed.
    monkeypatch.setattr(we, "_temporal", lambda *a, **k: pytest.fail("completed model recomputed"))
    we.infer("temporal", 42, root, pin, device="cpu")
    (directory / "predictions.npz").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="artifact changed"):
        we.infer("temporal", 42, root, pin, device="cpu")


def test_a_model_that_does_not_reproduce_its_export_is_refused(workspace):
    root, pin, _ = workspace
    rel = f"{we.export_dir('temporal', 42)}/test.npz"
    with np.load(root / rel) as data:
        arrays = dict(data)
    arrays["probs"] = arrays["probs"].copy()
    arrays["probs"][0] = np.clip(arrays["probs"][0] + 0.01, 0, 1)   # an unchanged account
    np.savez_compressed(root / rel, **arrays)
    _repin(root, pin, rel)
    with pytest.raises(RuntimeError, match="did not reproduce"):
        we.infer("temporal", 42, root, pin, device="cpu")
    assert not (root / we.OUTPUT_SCOPE / "models/temporal/seed_42/predictions.npz").exists()


def test_baseline_reproduces_recorded_ap_and_keeps_full_window_scores(workspace):
    root, pin, meta = workspace
    we.infer("logistic_regression", 42, root, pin, device="cpu")
    directory = root / we.OUTPUT_SCOPE / "models/logistic_regression/seed_42"
    assert json.loads((directory / "reference_check.json").read_text())["abs_diff"] <= we.AP_TOLERANCE
    with np.load(directory / "full_window.npz") as data:
        assert list(data["account_ids"]) == list(meta["ids"])


def test_baseline_with_a_different_recorded_ap_is_refused(workspace):
    root, pin, _ = workspace
    rel = f"{we.model_dir('logistic_regression', 42)}/results.json"
    record = json.loads((root / rel).read_text())
    record["test_pr_auc"] += 0.01
    atomic_json(root / rel, record)
    _repin(root, pin, rel)
    with pytest.raises(RuntimeError, match="did not reproduce its recorded AP"):
        we.infer("logistic_regression", 42, root, pin, device="cpu")


def test_unpinned_or_changed_model_files_are_refused(workspace):
    root, pin, _ = workspace
    path = root / we.model_dir("temporal", 42) / "bilstm_classifier.pt"
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(RuntimeError, match="Pinned input mismatch"):
        we.infer("temporal", 42, root, pin, device="cpu")


def _fusion_sources(root, pin, meta):
    """The saved concat heads and their test predictions, pinned up front: the
    experiment identity includes the pin, which never changes in a real run."""
    rng = np.random.default_rng(13)
    for comparison, views in we.COMPARISONS.items():
        source = root / we.fusion_dir(comparison, 42)
        source.mkdir(parents=True)
        torch.manual_seed(len(views))
        model = build_model("concat", DIM, len(views), [8], 0.3)
        scalers = {v: {"mean": rng.normal(size=DIM), "std": rng.uniform(0.5, 2.0, size=DIM)} for v in views}
        checkpoint = {"state_dict": model.state_dict(), "strategy": "concat", "views": list(views),
                      "config": {"hidden_dims": (8,), "dropout": 0.3}, "scalers": scalers}
        torch.save(checkpoint, source / "fusion_model.pt")
        exported = [np.load(root / we.export_dir(v, 42) / "test.npz")["embeddings"] for v in views]
        probs = we.fusion_probs(checkpoint, views, exported, torch.device("cpu"))
        np.savez_compressed(source / "predictions_test.npz", account_ids=meta["ids"], probs=probs,
                            labels=meta["y_full"])
        atomic_json(source / "results.json", {"val_threshold": 0.5})
        atomic_json(source / "complete.json", {"files": {n: sha256(source / n) for n in
                                                         ("fusion_model.pt", "results.json", "predictions_test.npz")}})
        for name in ("fusion_model.pt", "complete.json", "results.json", "predictions_test.npz"):
            _repin(root, pin, f"{we.fusion_dir(comparison, 42)}/{name}")


def _fabricate(root, pin, meta):
    """Completed outputs standing in for the GPU-only models."""
    rng = np.random.default_rng(11)
    experiment = we.prepare(root, pin)
    labels, ids = meta["labels"], meta["ids"][:N_WINDOW]
    for model in ("semantic", "structural", "xgboost", "random_forest"):
        identity = {"experiment_hash": json_hash(experiment), "model": model, "seed": 42}
        directory = root / we.OUTPUT_SCOPE / "models" / model / "seed_42"
        directory.mkdir(parents=True)
        atomic_json(directory / "provenance.json", identity)
        arrays = {"account_ids": ids, "probs": rng.uniform(size=N_WINDOW).astype(np.float32),
                  "labels": labels["is_fraud_receiver"].to_numpy(np.int8),
                  "involved": labels["is_involved"].to_numpy(np.int8)}
        names = ["predictions.npz", "reference_check.json"]
        if model in we.ENCODERS:
            arrays["embeddings"] = rng.normal(size=(N_WINDOW, DIM)).astype(np.float32)
        else:
            atomic_npz(directory / "full_window.npz", account_ids=meta["ids"],
                       probs=rng.uniform(size=N_FULL).astype(np.float32), labels=meta["y_full"])
            names.append("full_window.npz")
            rel = f"{we.model_dir(model, 42)}/results.json"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            atomic_json(root / rel, {"val_threshold": 0.5})
        if model in ("semantic", "structural"):
            rel = f"{we.model_dir(model, 42)}/results.json"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            atomic_json(root / rel, {"val_threshold": 0.5})
        atomic_npz(directory / "predictions.npz", **arrays)
        atomic_json(directory / "reference_check.json", {"fabricated": True})
        we.finish(directory, identity, names)


def test_fusion_reproduces_saved_heads_and_summary_scores_the_predictions(workspace):
    root, pin, meta = workspace
    _fusion_sources(root, pin, meta)
    we.infer("temporal", 42, root, pin, device="cpu")
    we.infer("logistic_regression", 42, root, pin, device="cpu")
    _fabricate(root, pin, meta)
    we.fuse(42, root, pin, device="cpu")
    check = json.loads((root / we.OUTPUT_SCOPE / "fusion/STG/seed_42/reference_check.json").read_text())
    assert check["max_abs_prob_diff"] <= 1e-6 and check["compared"] == N_FULL
    out = we.summarize(root, pin)
    summary = json.loads((out / "summary.json").read_text())
    assert [p["id"] for p in summary["predictions"]] == ["P1a", "P1b", "P2", "P3", "P4"]
    assert all(isinstance(p["passed"], bool) for p in summary["predictions"])
    windows = {(r["window"], r["comparison"]) for r in summary["paired"]}
    assert ("corrected", "STG - ST") in windows and ("full", "STG - ST") in windows
    frame = pd.read_csv(out / "per_seed_metrics.csv")
    assert len(frame) == 2 * (len(we.MODELS) + len(we.COMPARISONS))
    assert set(frame.window) == {"full", "corrected"}


def test_fusion_head_that_does_not_reproduce_is_refused(workspace):
    root, pin, meta = workspace
    _fusion_sources(root, pin, meta)
    rel = f"{we.fusion_dir('ST', 42)}/predictions_test.npz"
    with np.load(root / rel) as data:
        arrays = dict(data)
    arrays["probs"] = np.clip(arrays["probs"] + 0.01, 0, 1)
    np.savez_compressed(root / rel, **arrays)
    _repin(root, pin, rel)
    we.infer("temporal", 42, root, pin, device="cpu")
    _fabricate(root, pin, meta)
    with pytest.raises(RuntimeError, match="did not reproduce"):
        we.fuse(42, root, pin, device="cpu")


def test_summary_requires_every_model_and_head(workspace):
    root, pin, _ = workspace
    we.infer("temporal", 42, root, pin, device="cpu")
    with pytest.raises(RuntimeError, match="incomplete"):
        we.summarize(root, pin)


def test_evaluate_predictions_is_mechanical():
    rows = []
    for window, values in {"corrected": {"structural": (0.05, 0.6), "temporal": (0.09, 0.9), "xgboost": (0.06, 0.9)},
                           "full": {"structural": (0.04, 0.01), "temporal": (0.26, 0.9), "xgboost": (0.14, 0.9)}}.items():
        for model, (ap, median) in values.items():
            rows.append({"model": model, "window": window, "ap": ap, "median_prob_positive": median})
    paired = [{"window": "corrected", "comparison": "STG - ST", "delta_ap": d} for d in (0.01, -0.02, 0.03, 0.02, 0.0)]
    outcome = {p["id"]: p for p in we.evaluate_predictions(rows, {"paired": paired})}
    assert outcome["P1a"]["passed"] and outcome["P1b"]["passed"]
    assert outcome["P2"]["value"] == {"mean": pytest.approx(0.008), "positive_seeds": 3} and outcome["P2"]["passed"]
    assert outcome["P3"]["passed"]                      # 0.09 <= 0.5 * 0.26
    assert outcome["P4"]["passed"]                      # 1.5 < 1.857
    rows[0]["ap"] = 0.01
    assert not {p["id"]: p for p in we.evaluate_predictions(rows, {"paired": paired})}["P1b"]["passed"]


def test_restore_names_the_push_command_when_inputs_are_not_uploaded(tmp_path, monkeypatch):
    pin = {"schema": 1, "window": we.WINDOW, "input_fingerprint": we.FINGERPRINT,
           "files": {f"{we.EVAL_INPUTS}/labels.parquet": {"sha256": "a" * 64, "size": 3}}}
    remote = tmp_path / "manifest.json"
    atomic_json(remote, {"files": {}})
    calls = []
    hub = types.SimpleNamespace(
        HfApi=lambda: types.SimpleNamespace(repo_info=lambda *a, **k: types.SimpleNamespace(sha="c" * 40)),
        hf_hub_download=lambda repo, name, **k: calls.append(name) or str(remote))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with pytest.raises(RuntimeError, match="sync_hf.py push"):
        we.restore_inputs(tmp_path, pin)
    assert calls == ["state_manifest.json"]


def test_restore_downloads_verifies_and_keeps_matching_files(tmp_path, monkeypatch):
    store = tmp_path / "remote"
    store.mkdir()
    (store / "a.bin").write_bytes(b"alpha")
    (store / "b.bin").write_bytes(b"beta")
    files = {f"{we.EVAL_INPUTS}/a.bin": store / "a.bin", f"{we.EVAL_INPUTS}/b.bin": store / "b.bin"}
    entries = {rel: {"sha256": sha256(p), "size": p.stat().st_size} for rel, p in files.items()}
    atomic_json(store / "state_manifest.json", {"files": entries})
    pin = {"schema": 1, "window": we.WINDOW, "input_fingerprint": we.FINGERPRINT, "files": entries}
    root = tmp_path / "work"
    (root / we.EVAL_INPUTS).mkdir(parents=True)
    (root / f"{we.EVAL_INPUTS}/a.bin").write_bytes(b"alpha")      # already restored
    downloads = []

    def download(repo, name, **kwargs):
        downloads.append((name, kwargs["revision"]))
        return str(store / "state_manifest.json") if name == "state_manifest.json" else str(files[name])

    hub = types.SimpleNamespace(
        HfApi=lambda: types.SimpleNamespace(repo_info=lambda *a, **k: types.SimpleNamespace(sha="d" * 40)),
        hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert we.restore_inputs(root, pin) == "d" * 40
    assert (root / f"{we.EVAL_INPUTS}/b.bin").read_bytes() == b"beta"
    assert downloads == [("state_manifest.json", "d" * 40), (f"{we.EVAL_INPUTS}/b.bin", "d" * 40)]
    (root / f"{we.EVAL_INPUTS}/a.bin").write_bytes(b"other")
    with pytest.raises(RuntimeError, match="Pinned input mismatch"):
        we.restore_inputs(root, pin)


def test_paths_cannot_escape_the_workspace(tmp_path):
    with pytest.raises(ValueError):
        we.inside(tmp_path, "../outside")


def test_inputs_and_outputs_live_where_every_pinned_sync_tool_accepts_them():
    """A path outside sync_hf's managed directories would make older pinned
    notebooks reject the merged remote manifest on their next pull."""
    from scripts import sync_hf
    from src.ibm_aml import eval_inputs
    assert (eval_inputs.OUTPUT_ROOT / we.WINDOW).relative_to(we.ROOT).as_posix() == we.EVAL_INPUTS
    for rel in (f"{we.EVAL_INPUTS}/labels.parquet",
                f"results/ibm_aml/evaluations/{we.FINGERPRINT}/{we.WINDOW}/summary.json"):
        assert sync_hf.selected(rel), rel
