"""Multi-GNN benchmark: formatting fidelity, official graph pipeline, scoring.

Tests that need IBM's code run against a checkout of IBM/Multi-GNN at the
pinned commit (MULTIGNN_DIR, or external/Multi-GNN); they are skipped where no
checkout exists. The Colab notebook clones it before running these tests.
"""
from datetime import datetime
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.ibm_aml import multignn_bench as mb
from src.ibm_aml import multignn_inputs as mi
from src.provenance import atomic_json, sha256


def _has_official():
    try:
        mb.multignn_dir()
        return True
    except Exception:
        return False


official = pytest.mark.skipif(not _has_official(), reason="no IBM/Multi-GNN checkout at the pinned commit")

CURRENCIES = ["US Dollar", "Euro", "Yuan", "Bitcoin"]
FORMATS = ["Cheque", "ACH", "Wire", "Cash", "Credit Card"]


def _raw(n=60, seed=0):
    rng = np.random.default_rng(seed)
    minutes = np.sort(rng.integers(0, 3 * 1440, n))
    minutes[0] = 20
    rows = []
    for m in rng.permutation(minutes):          # file order is not time order
        stamp = (pd.Timestamp("2022-09-01") + pd.Timedelta(minutes=int(m))).strftime("%Y/%m/%d %H:%M")
        rows.append([stamp, f"{rng.integers(1, 4):03d}", f"80{rng.integers(0, 9):07X}",
                     f"{rng.integers(1, 4):03d}", f"80{rng.integers(0, 9):07X}",
                     f"{rng.uniform(1, 1e5):.2f}", rng.choice(CURRENCIES), f"{rng.uniform(1, 1e5):.2f}",
                     rng.choice(CURRENCIES), rng.choice(FORMATS), str(int(rng.random() < 0.1))])
    columns = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received",
               "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
    return pd.DataFrame(rows, columns=columns)


def _official_loop(raw):
    """Line-by-line port of format_kaggle_files.py (without datatable)."""
    currency, fmt, account, out, first = {}, {}, {}, [], None

    def code(name, table):
        return table.setdefault(name, len(table))

    for i, r in enumerate(raw.itertuples(index=False)):
        stamp = datetime.strptime(r[0], "%Y/%m/%d %H:%M")
        if first is None:
            first = datetime(stamp.year, stamp.month, stamp.day).timestamp() - 10
        ts = stamp.timestamp() - first
        cur1, cur2 = code(r[6], currency), code(r[8], currency)
        f = code(r[9], fmt)
        source, target = code(r[1] + r[2], account), code(r[3] + r[4], account)
        out.append((i, source, target, int(ts), float("%f" % float(r[7])), cur2,
                    float("%f" % float(r[5])), cur1, f, int(r[10])))
    frame = pd.DataFrame(out, columns=mi.OFFICIAL_COLUMNS)
    return frame.sort_values("Timestamp", kind="stable").reset_index(drop=True)


def test_vectorised_formatter_equals_the_official_loop():
    raw = _raw()
    pd.testing.assert_frame_equal(mi.format_like_official(raw), _official_loop(raw), check_dtype=False)


def test_project_keys_minutes_and_prefix_graphs():
    raw = _raw()
    keyed = mi.with_project_keys(mi.format_like_official(raw), raw)
    # Official seconds and project minutes differ by one constant offset (exactly
    # 60*t + 10 on the real data, where build() checks it).
    assert np.ptp(keyed["Timestamp"].to_numpy() - 60 * keyed["t"].to_numpy()) == 0
    first = keyed.iloc[0]
    row = raw.iloc[int(first["EdgeID"])]
    assert first["src_key"] == f"{row.iloc[1]}_{row.iloc[2]}" and first["dst_key"] == f"{row.iloc[3]}_{row.iloc[4]}"
    with pytest.raises(RuntimeError, match="not sorted"):
        mi.graph_sizes(keyed.iloc[::-1])


# ── Synthetic benchmark workspace ────────────────────────────────────────────

def _edges(seed=3):
    """~400 transactions spread over every window, 30 accounts."""
    rng = np.random.default_rng(seed)
    parts = [(0, 9535, 200), (9536, 11716, 80), (11717, 14399, 80), (14400, 25458, 40)]
    t = np.sort(np.concatenate([rng.integers(lo, hi + 1, n) for lo, hi, n in parts]))
    n = len(t)
    src, dst = rng.integers(0, 30, n), rng.integers(0, 30, n)
    label = (rng.random(n) < 0.15).astype(int)
    for lo, hi, _ in parts:                              # a positive in every window
        label[np.flatnonzero((t >= lo) & (t <= hi))[:2]] = 1
    return pd.DataFrame({
        "EdgeID": np.arange(n), "from_id": src, "to_id": dst, "Timestamp": t * 60 + 10,
        "Amount Sent": rng.uniform(1, 1e4, n), "Sent Currency": rng.integers(0, 4, n),
        "Amount Received": rng.uniform(1, 1e4, n), "Received Currency": rng.integers(0, 4, n),
        "Payment Format": rng.integers(0, 5, n), "Is Laundering": label, "t": t,
        "src_key": [f"acct_{i:02d}" for i in src], "dst_key": [f"acct_{i:02d}" for i in dst]})


def _window_labels(frame, lo, hi):
    window = frame[(frame.t > lo) & (frame.t <= hi)]
    receiver = window.groupby("dst_key")["Is Laundering"].max()
    senders = set(window.loc[window["Is Laundering"] == 1, "src_key"])
    labels = pd.DataFrame({"is_fraud_receiver": receiver.astype(np.int8)})
    labels["is_involved"] = np.maximum(labels.is_fraud_receiver, labels.index.isin(senders).astype(np.int8))
    labels["tail_active"] = np.int8(0)
    labels.index.name = "account_id"
    return labels


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "OUTPUT_SCOPE", "results/multignn_fixture")
    root = tmp_path
    frame = _edges()
    inputs = root / mb.INPUTS
    inputs.mkdir(parents=True)
    frame.to_parquet(inputs / "transactions.parquet", index=False)
    sizes = mi.graph_sizes(frame)
    files = ["transactions.parquet"]
    if _has_official():
        for name, size in sizes.items():
            mi.official_ports(str(mb.multignn_dir()), str(inputs / "transactions.parquet"), size["edges"],
                              str(inputs / f"ports_{name}.npz"))
            files.append(f"ports_{name}.npz")
    atomic_json(inputs / "build_manifest.json", {
        "multignn_commit": mi.MULTIGNN_COMMIT, "graphs": sizes,
        "files": {f: {"sha256": sha256(inputs / f), "size": (inputs / f).stat().st_size} for f in files}})
    b = mi.BOUNDS
    (root / "data/processed/ibm_aml").mkdir(parents=True, exist_ok=True)
    _window_labels(frame, b["train"], b["val"])[["is_fraud_receiver"]].to_parquet(root / mb.VAL_TABLE)
    (root / mb.WINDOW_LABELS).mkdir(parents=True)
    _window_labels(frame, b["val"], b["test_corrected"]).to_parquet(root / mb.WINDOW_LABELS / "labels.parquet")
    _window_labels(frame, b["val"], b["test_full"]).to_parquet(root / mb.WINDOW_LABELS / "full_window_labels.parquet")
    (root / mb.OUR_SUMMARY).parent.mkdir(parents=True)
    atomic_json(root / mb.OUR_SUMMARY, {"models": [
        {"window": "corrected", "model": m, "ap_mean": 0.1, "ap_involved_mean": 0.1, "precision_at_100_mean": 0.3}
        for m in ("STG", "TG", "ST", "temporal", "structural", "xgboost")]})
    pin = {"schema": 1, "benchmark": "multignn_pna_v1", "multignn_commit": mi.MULTIGNN_COMMIT,
           "files": {rel: {"sha256": sha256(root / rel), "size": (root / rel).stat().st_size}
                     for rel in mb.required_files(root)}}
    return root, pin, frame, sizes


def test_account_score_is_the_max_over_received_window_transactions(workspace):
    root, _, frame, sizes = workspace
    size = sizes["test_corrected"]
    ids = np.arange(size["seed_start"], size["edges"])
    probs = np.linspace(0.01, 0.99, len(ids))
    labels = mb.labels_for(root, "test_corrected", frame, sizes)
    receiver, involved = mb.account_scores(frame, sizes, "test_corrected", ids, probs, labels)
    window = frame.iloc[size["seed_start"]:size["edges"]].assign(p=probs)
    for account, score, inv in zip(labels.index, receiver, involved):
        assert score == window.loc[window.dst_key == account, "p"].max()
        assert inv == window.loc[(window.dst_key == account) | (window.src_key == account), "p"].max()
    with pytest.raises(RuntimeError, match="cover the window"):
        mb.account_scores(frame, sizes, "test_corrected", ids[1:], probs[1:], labels)
    stranger = pd.concat([labels, pd.DataFrame({"is_fraud_receiver": [0], "is_involved": [0]}, index=["nobody"])])
    with pytest.raises(RuntimeError, match="without a received"):
        mb.account_scores(frame, sizes, "test_corrected", ids, probs, stranger)


def test_validation_involvement_adds_in_window_laundering_senders(workspace):
    root, _, frame, sizes = workspace
    labels = mb.labels_for(root, "val", frame, sizes)
    expected = _window_labels(frame, mi.BOUNDS["train"], mi.BOUNDS["val"])
    assert np.array_equal(labels["is_involved"].to_numpy(), expected.sort_index()["is_involved"].to_numpy())


@official
def test_precomputed_ports_equal_the_official_add_ports(workspace):
    root, _, frame, sizes = workspace
    ofc = mb.official()
    n = sizes["val"]["edges"]
    times = torch.Tensor((frame.Timestamp - frame.Timestamp.min()).to_numpy())
    edges = torch.LongTensor(frame[["from_id", "to_id"]].to_numpy().T)
    graph = ofc.data_util.GraphData(x=torch.ones(int(edges.max()) + 1, 1), edge_index=edges[:, :n],
                                    edge_attr=torch.zeros(n, 1), y=torch.zeros(n), timestamps=times[:n])
    graph.add_ports()
    ports = np.load(root / mb.INPUTS / "ports_val.npz")
    assert np.array_equal(graph.edge_attr[:, 1].numpy(), ports["in_ports"])
    assert np.array_equal(graph.edge_attr[:, 2].numpy(), ports["out_ports"])


@official
def test_graphs_equal_the_official_get_data_pipeline(workspace):
    """Our prefix graphs vs GraphData + add_ports + z_norm + create_hetero_obj."""
    root, _, frame, sizes = workspace
    ofc = mb.official()
    args = mb.SimpleNamespace(**mb.OPTIONS)
    ports = {name: dict(np.load(root / mb.INPUTS / f"ports_{name}.npz")) for name in mi.GRAPHS}
    ours = mb.build_graphs(frame, sizes, ports, ofc, args)
    edges = frame.copy()
    edges["Timestamp"] = edges["Timestamp"] - edges["Timestamp"].min()
    x = torch.ones(int(edges[["from_id", "to_id"]].to_numpy().max()) + 1, 1)
    ts = torch.Tensor(edges["Timestamp"].to_numpy())
    y = torch.LongTensor(edges["Is Laundering"].to_numpy())
    ei = torch.LongTensor(edges[["from_id", "to_id"]].to_numpy().T)
    ea = torch.tensor(edges[mb.EDGE_FEATURES].to_numpy()).float()
    for name in ("train", "test_corrected"):
        n = sizes[name]["edges"]
        graph = ofc.data_util.GraphData(x=x, y=y[:n], edge_index=ei[:, :n], edge_attr=ea[:n], timestamps=ts[:n])
        graph.add_ports()
        graph.x = ofc.data_util.z_norm(x)
        graph.edge_attr = ofc.data_util.z_norm(graph.edge_attr)
        expected = ofc.data_util.create_hetero_obj(graph.x, graph.y, graph.edge_index, graph.edge_attr,
                                                   graph.timestamps, args)
        for key in (("node", "to", "node"), ("node", "rev_to", "node")):
            assert torch.equal(ours[name][key].edge_index, expected[key].edge_index)
            assert torch.allclose(ours[name][key].edge_attr, expected[key].edge_attr)
        assert torch.equal(ours[name]["node"].x, expected["node"].x)
        assert torch.equal(ours[name]["node", "to", "node"].y, expected["node", "to", "node"].y)


@official
def test_train_resume_evaluate_and_summarize_end_to_end(workspace, monkeypatch):
    root, pin, frame, sizes = workspace
    monkeypatch.setattr(mb, "MAX_EPOCHS", 2)
    mb.train(42, 1, root, pin, device="cpu")
    directory = root / mb.OUTPUT_SCOPE / "seed_42"
    status = json.loads((directory / "train_status.json").read_text())
    assert status == {**status, "finished": False, "epoch": 1}
    with pytest.raises(RuntimeError, match="not finished"):
        mb.evaluate(42, root, pin, device="cpu")
    mb.train(42, 5, root, pin, device="cpu")                    # resumes, stops at the cap
    status = json.loads((directory / "train_status.json").read_text())
    assert status["finished"] and status["epoch"] == 2
    results = mb.evaluate(42, root, pin, device="cpu")
    for rule in ("best_ap", "best_f1"):
        for name in ("val", "test_corrected", "test_full"):
            entry = results[f"{rule}/{name}"]
            assert entry["edges"] == sizes[name]["seeds"] and 0 <= entry["ap"] <= 1
    with np.load(directory / "predictions_test_corrected.npz") as data:
        assert len(data["account_ids"]) == len(mb.labels_for(root, "test_corrected", frame, sizes))
    run = mb.prepare(root, 42, torch.device("cpu"))
    first, second = mb.predict(run, "val", "cpu", 42), mb.predict(run, "val", "cpu", 42)
    assert np.array_equal(first[1], second[1])                # seeded evaluation is repeatable
    out = mb.summarize(root, pin)
    assert json.loads((out / "summary.json").read_text())["seeds_evaluated"] == [42]
    mb.train(42, 5, root, pin, device="cpu")                    # finished seeds are skipped


def test_paths_cannot_escape(tmp_path):
    with pytest.raises(ValueError):
        mb.inside(tmp_path, "../outside")


def test_batch_size_is_a_registered_setting_with_its_own_scope(monkeypatch):
    import importlib
    monkeypatch.delenv("TRIE_MULTIGNN_OUTPUT", raising=False)
    try:
        monkeypatch.setenv("TRIE_MULTIGNN_BATCH", "4096")
        module = importlib.reload(mb)
        assert module.OPTIONS["batch_size"] == 4096
        assert module.OUTPUT_SCOPE.endswith("/multignn_pna_b4096_v1")
        assert module.protocol.__module__ == module.__name__
        monkeypatch.setenv("TRIE_MULTIGNN_BATCH", "1000")
        with pytest.raises(ValueError, match="TRIE_MULTIGNN_BATCH"):
            importlib.reload(mb)
    finally:
        monkeypatch.delenv("TRIE_MULTIGNN_BATCH", raising=False)
        module = importlib.reload(mb)
    assert module.OPTIONS["batch_size"] == 8192 and module.OUTPUT_SCOPE.endswith("/multignn_pna_v1")


# ── Progress reporting (src/ibm_aml/multignn_progress.py) ────────────────────

def test_progress_loader_passes_batches_through_and_reports_on_schedule():
    from src.ibm_aml.multignn_progress import ProgressLoader

    class Loader:
        data = "graph"

        def __iter__(self):
            return iter(range(20))

        def __len__(self):
            return 20

    ticks, lines = iter(range(0, 1000, 3)), []
    loader = ProgressLoader(Loader(), "seed 42 training", clock=lambda: next(ticks), report=lines.append,
                            every_seconds=10_000)
    assert list(loader) == list(range(20)) and loader.data == "graph" and len(loader) == 20
    assert [line.split(":")[1].split("(")[0].strip() for line in lines] == [f"{i}/20 batches" for i in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20)]
    timed = ProgressLoader(Loader(), "x", every_fraction=1.0, every_seconds=5, clock=lambda: next(ticks),
                           report=lines.append)
    lines.clear()
    list(timed)
    assert len(lines) >= 10                                    # every ~2 batches by time, plus the last


@official
def test_progress_output_does_not_change_training(workspace, monkeypatch, capsys):
    from src.ibm_aml import multignn_progress
    root, pin, _, _ = workspace
    monkeypatch.setattr(mb, "MAX_EPOCHS", 2)
    monkeypatch.setattr(mb, "OUTPUT_SCOPE", "results/plain")
    mb.train(42, 5, root, pin, device="cpu")
    monkeypatch.setattr(mb, "prepare", mb.prepare)             # restored after the test
    multignn_progress.install()
    multignn_progress.install()                                # idempotent
    monkeypatch.setattr(mb, "OUTPUT_SCOPE", "results/with_progress")
    capsys.readouterr()
    mb.train(42, 5, root, pin, device="cpu")
    output = capsys.readouterr().out
    assert "seed 42 training:" in output and "seed 42 validation:" in output and "Prepared in" in output
    plain = torch.load(root / "results/plain/seed_42" / mb.SEED_STATE, weights_only=False)["history"]
    watched = torch.load(root / "results/with_progress/seed_42" / mb.SEED_STATE, weights_only=False)["history"]
    assert [h["val_account_ap"] for h in plain] == [h["val_account_ap"] for h in watched]
    assert [h["train_edge_f1"] for h in plain] == [h["train_edge_f1"] for h in watched]
    status = multignn_progress.seed_status(42, root)
    assert "2 epochs done" in status and "best validation account AP" in status
