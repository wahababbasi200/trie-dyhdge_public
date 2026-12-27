"""Multi-PNA as the fusion's structural view: embedding definition, the edge
pass against the benchmark's, the export gate, fusion heads and the summary.

Tests that need IBM's code are skipped without a pinned Multi-GNN checkout
(MULTIGNN_DIR, or external/Multi-GNN), as in test_ibm_aml_multignn.py.
"""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.fusion import ibm_experiment as fusion
from src.ibm_aml import multignn_bench as mb
from src.ibm_aml import multignn_inputs as mi
from src.ibm_aml import multipna_view as mpv
from src.ibm_aml import window_eval as we
from src.provenance import atomic_json, bind_directory, json_hash, sha256
from tests.test_ibm_aml_multignn import _window_labels, official, workspace  # noqa: F401  (fixture)


# ── Embedding definition ─────────────────────────────────────────────────────

def _edges_frame():
    """Nine edges of one window; acct_x receives from outside the table."""
    dst = ["b", "a", "b", "c", "a", "x", "b", "c", "a"]
    return pd.DataFrame({"dst_key": ["z"] * 2 + dst, "src_key": "s"})


def test_account_embedding_is_top_edge_max_mean_and_logit():
    frame, size = _edges_frame(), {"seed_start": 2, "edges": 11}
    rng = np.random.default_rng(0)
    reps = rng.normal(size=(9, mpv.EDGE_DIM)).astype(np.float32)
    probs = np.array([0.2, 0.7, 0.9, 0.1, 0.7, 0.99, 0.3, 0.4, 0.5])   # a ties at 0.7: edges 3 and 6
    logodds = np.log(probs / (1 - probs))
    accounts = np.array(["a", "b", "c"])
    ids = np.arange(2, 11)
    embedding, score, counts = mpv.account_embeddings(frame, size, accounts, ids, probs, logodds, reps)
    assert embedding.shape == (3, mpv.EMBEDDING_DIM) and embedding.dtype == np.float32
    assert counts.tolist() == [3, 3, 2]
    for row, (account, top) in enumerate([("a", 1), ("b", 2), ("c", 7)]):   # first of a's tied edges
        mine = [i for i, d in enumerate(_edges_frame().dst_key[2:]) if d == account]
        h = reps[mine]
        assert np.array_equal(embedding[row, :60], reps[top])
        assert np.array_equal(embedding[row, 60:120], h.max(axis=0))
        assert np.allclose(embedding[row, 120:180], h.mean(axis=0), atol=1e-6)
        assert np.isclose(embedding[row, 180], logodds[top]) and score[row] == probs[mine].max()
    # The score is the benchmark's account score.
    labels = pd.DataFrame({"is_fraud_receiver": [0, 1, 0], "is_involved": [0, 1, 0]}, index=accounts)
    window = frame.assign(**{"src_key": "s"})
    receiver, _ = mb.account_scores(window, {"w": size}, "w", ids, probs, labels)
    assert np.array_equal(receiver, score)
    with pytest.raises(RuntimeError, match="without a received"):
        mpv.account_embeddings(frame, size, np.array(["a", "b", "c", "d"]), ids, probs, logodds, reps)
    with pytest.raises(RuntimeError, match="cover the window"):
        mpv.account_embeddings(frame, size, accounts, ids[1:], probs[1:], logodds[1:], reps[1:])


def test_window_tables_require_edge_labels_to_reproduce_each_table(tmp_path, monkeypatch):
    frame = pd.DataFrame({"dst_key": ["a", "b", "a", "c"], "Is Laundering": [0, 1, 1, 0]})
    sizes = {name: {"seed_start": 0, "edges": 4} for name in mpv.WINDOWS}
    monkeypatch.setattr(mpv, "TABLES", {name: f"{name}.parquet" for name in mpv.WINDOWS})
    for name in mpv.WINDOWS:
        pd.DataFrame({"is_fraud_receiver": [1, 0, 1]}, index=["b", "c", "a"]).to_parquet(tmp_path / f"{name}.parquet")
    tables = mpv.window_tables(tmp_path, frame, sizes)
    assert tables["train"].index.tolist() == ["a", "b", "c"]          # sorted like every export
    pd.DataFrame({"is_fraud_receiver": [0, 1]}, index=["a", "b"]).to_parquet(tmp_path / "val.parquet")
    with pytest.raises(RuntimeError, match="do not reproduce the val"):
        mpv.window_tables(tmp_path, frame, sizes)
    pd.DataFrame({"is_fraud_receiver": [1, 0]}, index=["a", "d"]).to_parquet(tmp_path / "val.parquet")
    with pytest.raises(RuntimeError, match="without a received"):
        mpv.window_tables(tmp_path, frame, sizes)


def test_paired_interval_and_fixed_wording():
    result = mpv.paired([0.01, 0.02, 0.03])
    assert result["mean_delta_ap"] == pytest.approx(0.02) and result["sd"] == pytest.approx(0.01)
    assert result["ci95_low"] == pytest.approx(0.02 - 4.302653 * 0.01 / np.sqrt(3), abs=1e-6)
    assert result["verdict"] == "not detected" and result["positive_seeds"] == 3
    assert mpv.paired([0.02, 0.021, 0.019])["verdict"] == "adds"
    assert mpv.paired([-0.02, -0.021, -0.019])["verdict"] == "hurts"
    assert mpv.paired([0.05])["verdict"] == "insufficient seeds"


def test_reproduction_gate_passes_float_noise_and_stops_a_different_model(tmp_path):
    ids, probs = np.arange(5), np.array([0.1, 0.2, 0.3, 0.9, 0.5])
    accounts, scores = np.array(["a", "b", "c"]), np.array([0.2, 0.9, 0.5])
    path = tmp_path / "saved.npz"

    def save(shift):
        np.savez(path, edge_ids=ids, edge_probs=(probs + shift).astype(np.float32), account_ids=accounts,
                 scores=(scores + shift).astype(np.float32), labels=np.array([0, 1, 0], dtype=np.int8))

    save(5e-4)                                        # v1's noise was at most 1.15e-4
    check = mpv.reproduction(path, ids, probs, accounts, scores)
    assert check["max_abs_edge_prob_diff"] == pytest.approx(5e-4, abs=1e-6)
    assert check["ap_recomputed"] == check["ap_saved"] == 1.0
    save(0.02)                                        # the size of a real pipeline difference
    with pytest.raises(RuntimeError, match="Did not reproduce"):
        mpv.reproduction(path, ids, probs, accounts, scores)


# ── Against the official code ────────────────────────────────────────────────

def _benchmark(root, pin, monkeypatch):
    """A finished, evaluated and summarised benchmark seed 42 in the fixture scope."""
    monkeypatch.setattr(mb, "MAX_EPOCHS", 2)
    mb.train(42, 5, root, pin, device="cpu")
    mb.evaluate(42, root, pin, device="cpu")
    mb.summarize(root, pin)
    monkeypatch.setattr(mpv, "BENCHMARK_SCOPE", mb.OUTPUT_SCOPE)
    monkeypatch.setattr(mpv, "BENCHMARK_BATCH", mb.BATCH_SIZE)


def _configs(root, seeds=(42,), dim=8, source_scope="results/fixture/clean_v1", files=None):
    atomic_json(root / fusion.MANIFEST, {
        "schema": 1, "dataset": "ibm_aml", "input_fingerprint": mpv.FINGERPRINT, "source_scope": source_scope,
        "state_repo": "owner/state", "revision": "b" * 40, "seeds": list(seeds), "embedding_dim": dim,
        "files": files or {}})
    atomic_json(root / we.PIN, {"schema": 1, "window": we.WINDOW, "input_fingerprint": mpv.FINGERPRINT, "files": {}})


@official
def test_edge_pass_is_the_benchmark_pass_and_captures_the_classifier_input(workspace):
    root, _, _, _ = workspace
    run = mb.prepare(root, 42, torch.device("cpu"))
    ids, probs = mb.predict(run, "val", "cpu", 42)
    same_ids, same_probs, logodds, reps = mpv.edge_representations(run, "val", "cpu", 42)
    assert np.array_equal(ids, same_ids) and np.array_equal(probs, same_probs)
    assert reps.shape == (len(ids), mpv.EDGE_DIM) and np.allclose(1 / (1 + np.exp(-logodds)), probs, atol=1e-6)
    classifier = torch.nn.Sequential(*[run.model.get_submodule(f"mlp.{i}.node__to__node") for i in range(7)]).eval()
    with torch.no_grad():
        out = classifier(torch.from_numpy(reps))
    assert np.allclose((out[:, 1] - out[:, 0]).numpy(), logodds, atol=1e-4)    # h(e) feeds the classifier


@official
def test_export_reproduces_the_benchmark_then_embeds_every_window(workspace, monkeypatch, capsys):
    root, pin, frame, _ = workspace
    _benchmark(root, pin, monkeypatch)
    b = mi.BOUNDS
    _window_labels(frame, -1, b["train"])[["is_fraud_receiver"]].to_parquet(root / mpv.TABLES["train"])
    _window_labels(frame, b["val"], b["test_full"])[["is_fraud_receiver"]].to_parquet(root / mpv.TABLES["test_full"])
    _configs(root)
    monkeypatch.setattr(mpv, "OUTPUT_SCOPE", "results/multipna_fixture")
    monkeypatch.setattr(mpv, "trigger", lambda root=None: {"met": True, "multipna_ap": 1.0, "stg_ap": 0.1,
                                                           "seeds_evaluated": [42]})
    mpv.export(42, root, pin, device="cpu")
    directory = mpv.export_dir(root, 42)
    provenance = json.loads((directory / "export_provenance.json").read_text())
    for name in mpv.EVAL_WINDOWS:
        check = provenance["reproduction"][name]
        assert check["max_abs_edge_prob_diff"] < 1e-6 and check["tolerance"] == mpv.PROB_TOLERANCE
        assert check["ap_recomputed"] == pytest.approx(check["ap_saved"], abs=1e-9)
    for name in mpv.WINDOWS:
        with np.load(directory / f"{name}.npz") as data:
            table = pd.read_parquet(root / mpv.TABLES[name])
            assert np.array_equal(data["account_ids"], np.sort(table.index.astype(str).to_numpy()))
            assert data["embeddings"].shape == (len(table), mpv.EMBEDDING_DIM)
            assert np.allclose(1 / (1 + np.exp(-data["embeddings"][:, -1])), data["probs"], atol=1e-5)
            assert (data["received"] >= 1).all()
    with np.load(directory / "test_corrected.npz") as ours, \
            np.load(root / mb.OUTPUT_SCOPE / "seed_42/predictions_test_corrected.npz") as saved:
        assert np.array_equal(ours["account_ids"], saved["account_ids"].astype(str))
        assert np.allclose(ours["probs"], saved["scores"], atol=1e-6)
    capsys.readouterr()
    mpv.export(42, root, pin, device="cpu")
    assert "SKIP verified completed export" in capsys.readouterr().out


# ── Fusion heads and summary, on fabricated inputs ───────────────────────────

SEEDS = (42, 123)
DIM = 8


def _labels(n, offset=0):
    return np.array([[0, 0, 0, 1][(i + offset) % 4] for i in range(n)], dtype=np.int8)


@pytest.fixture()
def fabricated(tmp_path, monkeypatch):
    """S/T exports, corrected-window results, a triggered benchmark and P exports."""
    rng = np.random.default_rng(7)
    root = tmp_path
    monkeypatch.setattr(mpv, "OUTPUT_SCOPE", "results/multipna_fixture")
    monkeypatch.setattr(mpv, "CONFIG", replace(fusion.REFERENCE, hidden_dims=(8,), batch_size=16, max_epochs=2,
                                               warmup_steps=0, evals_per_epoch=2, patience_evals=20))
    windows = {"train": (np.array([f"a{i:03d}" for i in range(80)]), _labels(80)),
               "val": (np.array([f"v{i:03d}" for i in range(32)]), _labels(32, 1)),
               "test_full": (np.array([f"t{i:03d}" for i in range(40)]), _labels(40, 2))}
    windows["test_corrected"] = (windows["test_full"][0][:36], _labels(36, 3))
    for name, (ids, y) in windows.items():
        path = root / mpv.TABLES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame({"is_fraud_receiver": y, "is_involved": np.maximum(y, _labels(len(y), 2))}, index=ids)
        frame.to_parquet(path)
    pd.read_parquet(root / mpv.TABLES["test_full"]).to_parquet(root / mb.WINDOW_LABELS / "full_window_labels.parquet")
    files, scope = [], "results/fixture/clean_v1"
    for split, name in (("train", "train"), ("val", "val"), ("test", "test_full")):
        files.append(f"data/processed/ibm_aml/{split}_accounts.parquet")
    for seed in SEEDS:
        for view in mpv.SOURCE_VIEWS:
            directory = root / scope / "fusion/embeddings" / view / f"seed_{seed}"
            directory.mkdir(parents=True)
            prov = {"dataset": "ibm_aml", "input_fingerprint": mpv.FINGERPRINT, "export_config": {"seed": seed},
                    "models": {"classifier" if view == "semantic" else "model": {"weights.pt": "a" * 64}}}
            atomic_json(directory / "export_provenance.json", prov)
            atomic_json(directory / "meta.json", {"seed": seed, "provenance": prov})
            record = f"{scope}/{fusion.SOURCE_RESULTS[view]}/seed_{seed}/results.json"
            atomic_json(root / record, {"dataset": "ibm_aml", "input_fingerprint": mpv.FINGERPRINT,
                                        "training_artifacts": {("classifier/" if view == "semantic" else "") + "weights.pt": "a" * 64}})
            files.append(record)
            for split, name in (("train", "train"), ("val", "val"), ("test", "test_full")):
                ids, y = windows[name]
                np.savez_compressed(directory / f"{split}.npz", account_ids=ids, labels=y,
                                    embeddings=(rng.normal(size=(len(y), DIM)) + y[:, None]).astype(np.float32),
                                    probs=np.full(len(y), 0.5, dtype=np.float32))
            files += [p.relative_to(root).as_posix() for p in directory.iterdir()]
    _configs(root, SEEDS, DIM, scope, {rel: {"sha256": sha256(root / rel), "size": (root / rel).stat().st_size}
                                       for rel in files})
    window_hash = json_hash(mpv.window_eval_identity(root))
    corrected_ids, corrected_y = windows["test_corrected"]
    corrected_involved = pd.read_parquet(root / mpv.TABLES["test_corrected"])["is_involved"].to_numpy()
    for seed in SEEDS:
        for kind, names in (("models", mpv.SOURCE_VIEWS), ("fusion", mpv.CONTEXT)):
            for name in names:
                directory = root / mpv.WINDOW_EVAL_SCOPE / kind / name / f"seed_{seed}"
                directory.mkdir(parents=True)
                arrays = {"account_ids": corrected_ids, "labels": corrected_y, "involved": corrected_involved,
                          "probs": rng.uniform(size=len(corrected_y)).astype(np.float32)}
                if kind == "models":
                    arrays["embeddings"] = (rng.normal(size=(36, DIM)) + corrected_y[:, None]).astype(np.float32)
                np.savez(directory / "predictions.npz", **arrays)
                atomic_json(directory / "reference_check.json", {})
                key = "model" if kind == "models" else "comparison"
                we.finish(directory, {"experiment_hash": window_hash, key: name, "seed": seed},
                          ["predictions.npz", "reference_check.json"])
    bench = root / mpv.BENCHMARK_SCOPE
    atomic_json(bench / "experiment.json", {"benchmark": "fixture"})
    for seed in SEEDS:
        atomic_json(bench / f"seed_{seed}/results.json", {})
        atomic_json(bench / f"seed_{seed}/provenance.json",
                    {"experiment_hash": json_hash({"benchmark": "fixture"}), "seed": seed})
    atomic_json(bench / "summary.json", {"seeds_evaluated": list(SEEDS), "multignn": [
        {"rule": "best_ap", "window": "test_corrected", "ap_mean": 0.30}]})
    atomic_json(root / mb.OUR_SUMMARY, {"models": [{"window": "corrected", "model": "STG", "ap_mean": 0.163}]})
    return root, windows, rng


def _export(root, windows, rng, seed, shuffle=False):
    """A completed P export, written the way `export` writes one."""
    experiment = mpv.prepare(root)
    identity = {"experiment_hash": json_hash(experiment), "stage": "export", "seed": seed}
    directory = mpv.export_dir(root, seed)
    bind_directory(directory, identity)
    for name, (ids, y) in windows.items():
        ids = ids[::-1] if shuffle and name == "val" else ids
        embedding = (rng.normal(size=(len(y), mpv.EMBEDDING_DIM)) + y[:, None]).astype(np.float32)
        np.savez(directory / f"{name}.npz", account_ids=ids, embeddings=embedding, labels=y,
                 probs=rng.uniform(size=len(y)).astype(np.float32), received=np.ones(len(y), dtype=np.int64))
    atomic_json(directory / "export_provenance.json", {"seed": seed})
    we.finish(directory, identity, mpv.EXPORT_FILES)


def test_nothing_runs_unless_the_benchmark_met_the_trigger(fabricated):
    root, _, _ = fabricated
    atomic_json(root / mpv.BENCHMARK_SCOPE / "summary.json", {"seeds_evaluated": [42], "multignn": [
        {"rule": "best_ap", "window": "test_corrected", "ap_mean": 0.15}]})
    for step in (lambda: mpv.prepare(root), lambda: mpv.fuse(42, root, device="cpu"), lambda: mpv.summarize(root)):
        with pytest.raises(RuntimeError, match="Not triggered"):
            step()
    assert not mpv.output_root(root).exists()


def test_heads_train_on_aligned_views_and_the_summary_applies_the_registered_rules(fabricated, monkeypatch, capsys):
    root, windows, rng = fabricated
    for seed in SEEDS:
        _export(root, windows, rng, seed)
    with pytest.raises(RuntimeError, match="incomplete"):
        mpv.summarize(root)
    for seed in SEEDS:
        mpv.fuse(seed, root, device="cpu")
    head = mpv.head_dir(root, "STP", 42)
    results = json.loads((head / "results.json").read_text())
    assert results["view_columns"] == {"semantic": [0, 8], "temporal": [8, 16], "multipna": [16, 16 + 181]}
    assert results["val_threshold"] == results["test_corrected_threshold"] == results["test_full_threshold"]
    checkpoint = torch.load(head / "fusion_model.pt", weights_only=False)
    assert checkpoint["scaler_policy"]["fit_split"] == "train" and checkpoint["identity"]["comparison"] == "STP"
    with np.load(head / "predictions_test_corrected.npz") as data:
        assert np.array_equal(data["account_ids"], windows["test_corrected"][0])
        assert fusion.compute_metrics(data["labels"], data["probs"], results["val_threshold"])["pr_auc"] == \
            pytest.approx(results["test_corrected_pr_auc"])
    from src.fusion import train_fusion_v3
    monkeypatch.setattr(train_fusion_v3, "train_one", lambda *a, **k: pytest.fail("completed head retrained"))
    capsys.readouterr()
    mpv.fuse(42, root, device="cpu")
    assert capsys.readouterr().out.count("SKIP verified completed head") == 4
    summary = json.loads((mpv.summarize(root) / "summary.json").read_text())
    corrected = {c["id"]: c for c in summary["contrasts"] if c["window"] == "test_corrected"}
    assert sorted(corrected) == ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    assert all(c["n_seeds"] == 2 and c["verdict"] in ("adds", "not detected", "hurts") for c in corrected.values())
    assert {c["id"] for c in summary["contrasts"] if c["window"] == "val"} == {"C1", "C2", "C3", "C4", "C5"}
    assert set(summary["anchor"]) >= {"p_head_val_ap", "own_score_val_ap", "passed"}
    assert summary["predictions"][0]["passed"] == (corrected["C2"]["verdict"] == "not detected")
    assert summary["seeds"] == list(SEEDS) and summary["trigger"]["met"]


def test_views_that_disagree_on_rows_are_refused(fabricated):
    root, windows, rng = fabricated
    _export(root, windows, rng, 42, shuffle=True)
    with pytest.raises(RuntimeError, match="disagree"):
        mpv.fuse(42, root, device="cpu")


def test_paths_stay_where_the_backup_tool_accepts_them():
    from scripts.sync_hf import STATE_DIRS, under
    for path in (mpv.OUTPUT_SCOPE, mpv.BENCHMARK_SCOPE, mpv.WINDOW_EVAL_SCOPE):
        assert any(under(path, p) for p in STATE_DIRS)
    assert all(path.startswith(mpv.WINDOW_EVAL_SCOPE + "/") for path in mpv.window_paths())
