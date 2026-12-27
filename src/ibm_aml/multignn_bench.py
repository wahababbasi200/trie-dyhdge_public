"""
multignn_bench.py
-----------------
Benchmark IBM's published Multi-GNN (Multi-PNA+EU; Egressy et al., AAAI 2024)
on this project's IBM-AML account-window task. Protocol and deviations are
registered in docs/IBM_AML_MULTIGNN_BENCHMARK.md.

The official code (github.com/IBM/Multi-GNN at a pinned commit) is imported,
not copied: graph objects, z-normalisation, reverse message passing, ports,
ego IDs, loaders and the model all come from it. Two loops are reproduced
here because the official ones run all epochs, log to wandb and select on
transaction F1: one training epoch (identical to `train_hetero`) and the
evaluation pass (identical to `evaluate_hetero`, returning probabilities).

Commands:
    pin                 hash the inputs into the committed pin file
    restore-inputs      download every pinned file from one immutable HF revision
    verify              pinned bytes and the official checkout commit
    init                bind the output scope to this protocol
    train --seed S      run up to --epochs epochs, resumable; repeat until finished
    evaluate --seed S   score validation and both test windows with the selected epoch
    summarize           five-seed tables next to this project's models
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ibm_aml.multignn_inputs import GRAPHS, MULTIGNN_COMMIT
from src.provenance import atomic_json, atomic_npz, bind_directory, json_hash, sha256

FINGERPRINT = "238a4c76fc592a00"
STATE_REPO = "wahababbasi200/trie-dyhdge-state"
PIN = Path("configs/ibm_aml_multignn_inputs.json")
INPUTS = "data/processed/ibm_aml/benchmarks/multignn_v1"
WINDOW_LABELS = "data/processed/ibm_aml/eval_windows/pretail_v1"
VAL_TABLE = "data/processed/ibm_aml/val_accounts.parquet"
OUR_SUMMARY = f"results/ibm_aml/evaluations/{FINGERPRINT}/pretail_v1/summary.json"
# Published batch 8192 needs more than a T4's 14.5 GB; 4096 is the registered T4
# setting (docs/IBM_AML_MULTIGNN_BENCHMARK.md, amendment 2). Each batch size is a
# separate experiment with its own output scope.
PUBLISHED_BATCH = 8192
BATCH_SIZES = (8192, 4096)
BATCH_SIZE = int(os.environ.get("TRIE_MULTIGNN_BATCH", PUBLISHED_BATCH))
if BATCH_SIZE not in BATCH_SIZES:
    raise ValueError(f"TRIE_MULTIGNN_BATCH must be one of {BATCH_SIZES}, got {BATCH_SIZE}")
RUN_NAME = "multignn_pna_v1" if BATCH_SIZE == PUBLISHED_BATCH else f"multignn_pna_b{BATCH_SIZE}_v1"
OUTPUT_SCOPE = os.environ.get("TRIE_MULTIGNN_OUTPUT", f"results/ibm_aml/benchmarks/{FINGERPRINT}/{RUN_NAME}")
SEEDS = (42, 123, 456, 256, 789)
# Multi-PNA+EU exactly as published: `main.py --model pna --emlps --reverse_mp --ego --ports`
# with the repository's defaults (batch 8192, 100 epochs, 100 neighbours per hop).
OPTIONS = {"model": "pna", "emlps": True, "reverse_mp": True, "ego": True, "ports": True,
           "tds": False, "batch_size": BATCH_SIZE, "num_neighs": [100, 100], "data": "Small_HI", "tqdm": False}
EDGE_FEATURES = ["Timestamp", "Amount Received", "Received Currency", "Payment Format"]
MAX_EPOCHS = 100
PATIENCE = 10            # epochs without a validation account-AP improvement
TEST_WINDOWS = ("test_corrected", "test_full")
SEED_STATE = "training_state.pt"


# ── Official code ────────────────────────────────────────────────────────────

def multignn_dir():
    path = Path(os.environ.get("MULTIGNN_DIR", ROOT / "external" / "Multi-GNN"))
    if not (path / "models.py").is_file():
        raise FileNotFoundError(f"No Multi-GNN checkout at {path}; set MULTIGNN_DIR.")
    commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    if commit != MULTIGNN_COMMIT:
        raise RuntimeError(f"Multi-GNN checkout is at {commit}, expected {MULTIGNN_COMMIT}")
    return path


def official():
    """The official modules, imported from the pinned checkout."""
    path = str(multignn_dir())
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        import wandb  # noqa: F401
    except ImportError:
        # training.py imports wandb at module level but only calls it inside
        # train_gnn/train_hetero, which this benchmark does not use.
        import types
        sys.modules["wandb"] = types.ModuleType("wandb")
    import data_util, models, train_util, training, util  # noqa: E401
    return SimpleNamespace(data_util=data_util, models=models, train_util=train_util,
                           training=training, util=util)


def official_config(path=None):
    """The published PNA hyperparameters from the checkout's model_settings.json."""
    settings = json.loads((Path(path or multignn_dir()) / "model_settings.json").read_text())
    params = dict(settings["pna"]["params"])
    params["epochs"] = MAX_EPOCHS
    return params


# ── Paths, pin and restore ───────────────────────────────────────────────────

def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Path outside workspace: {relative}")
    return path


def required_files(root=ROOT):
    build = json.loads(inside(root, f"{INPUTS}/build_manifest.json").read_text())
    return ([f"{INPUTS}/{name}" for name in build["files"]] + [f"{INPUTS}/build_manifest.json", VAL_TABLE,
            f"{WINDOW_LABELS}/labels.parquet", f"{WINDOW_LABELS}/full_window_labels.parquet", OUR_SUMMARY])


def write_pin(root=ROOT, remote_revision=None):
    entries = {rel: {"sha256": sha256(inside(root, rel)), "size": inside(root, rel).stat().st_size}
               for rel in required_files(root)}
    pending = []
    if remote_revision is not None:
        remote = remote_manifest(remote_revision)
        for rel, entry in entries.items():
            found = remote.get(rel)
            if found is None and rel.startswith(INPUTS + "/"):
                pending.append(rel)
            elif found is None or found["sha256"] != entry["sha256"] or found["size"] != entry["size"]:
                raise RuntimeError(f"Remote state disagrees with local file: {rel}")
    pin = {"schema": 1, "benchmark": "multignn_pna_v1", "input_fingerprint": FINGERPRINT,
           "multignn_commit": MULTIGNN_COMMIT, "state_repo": STATE_REPO,
           "checked_against_remote": remote_revision, "awaiting_upload": pending, "files": entries}
    atomic_json(Path(root) / PIN, pin)
    print(f"Pinned {len(entries)} files -> {PIN}")
    if pending:
        print(f"Upload first: python scripts/sync_hf.py push --repo {STATE_REPO} --only {INPUTS}")
    return pin


def load_pin(root=ROOT):
    pin = json.loads((Path(root) / PIN).read_text(encoding="utf-8"))
    if pin.get("benchmark") != "multignn_pna_v1" or pin.get("multignn_commit") != MULTIGNN_COMMIT:
        raise ValueError("Unexpected Multi-GNN pin file")
    for rel in pin["files"]:
        inside(root, rel)
    return pin


def check_file(root, relative, entry):
    path = inside(root, relative)
    if not path.is_file() or path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
        raise RuntimeError(f"Pinned input mismatch: {relative}. Restore the pinned inputs first.")


def remote_manifest(revision):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(STATE_REPO, "state_manifest.json", repo_type="dataset", revision=revision)
    return json.loads(Path(path).read_text(encoding="utf-8"))["files"]


def resolve_revision(revision=""):
    from huggingface_hub import HfApi
    resolved = HfApi().repo_info(STATE_REPO, repo_type="dataset", revision=revision or "main").sha
    if not re.fullmatch(r"[0-9a-f]{40}", resolved):
        raise RuntimeError(f"Could not resolve an immutable state revision: {resolved!r}")
    return resolved


def restore_inputs(root=ROOT, pin=None, revision=""):
    from huggingface_hub import hf_hub_download
    root = Path(root)
    pin = pin or load_pin(root)
    resolved = resolve_revision(revision)
    remote = remote_manifest(resolved)
    missing = [rel for rel, entry in pin["files"].items()
               if remote.get(rel, {}).get("sha256") != entry["sha256"]
               or remote.get(rel, {}).get("size") != entry["size"]]
    if missing:
        hint = (f"\nUpload the benchmark inputs first:\n  python scripts/sync_hf.py push --repo {STATE_REPO} "
                f"--only {INPUTS}" if any(r.startswith(INPUTS + "/") for r in missing) else "")
        raise RuntimeError(f"Revision {resolved} lacks {len(missing)} pinned files (first: {missing[0]}).{hint}")
    for index, (rel, entry) in enumerate(pin["files"].items(), 1):
        target = inside(root, rel)
        if target.exists():
            check_file(root, rel, entry)
            continue
        cached = Path(hf_hub_download(STATE_REPO, rel, repo_type="dataset", revision=resolved))
        if cached.stat().st_size != entry["size"] or sha256(cached) != entry["sha256"]:
            raise RuntimeError(f"Download checksum mismatch: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".multignn.tmp")
        try:
            shutil.copyfile(cached, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Restored {index}/{len(pin['files'])}: {rel}", flush=True)
    atomic_json(root / ".multignn_inputs.json", {"repo": STATE_REPO, "revision": resolved})
    print(f"PINNED INPUTS RESTORED: {len(pin['files'])} files from {STATE_REPO}@{resolved}", flush=True)
    return resolved


def verify(root=ROOT, pin=None):
    pin = pin or load_pin(root)
    for rel, entry in pin["files"].items():
        check_file(root, rel, entry)
    build = json.loads(inside(root, f"{INPUTS}/build_manifest.json").read_text())
    for name, entry in build["files"].items():
        check_file(root, f"{INPUTS}/{name}", entry)
    if build["multignn_commit"] != MULTIGNN_COMMIT:
        raise RuntimeError("Inputs were built with a different Multi-GNN commit")
    multignn_dir()
    official()
    print(f"Verified {len(pin['files'])} pinned files and Multi-GNN {MULTIGNN_COMMIT[:12]}")
    print("MULTIGNN INPUTS VERIFIED")


# ── Graphs, exactly as the official get_data builds them ─────────────────────

def load_edges(root=ROOT):
    frame = pd.read_parquet(inside(root, f"{INPUTS}/transactions.parquet"))
    build = json.loads(inside(root, f"{INPUTS}/build_manifest.json").read_text())
    return frame, build["graphs"]


def build_graphs(frame, sizes, ports, ofc, args):
    """Mirror `get_data` for prefix graphs: features, ports, z-norm, reverse MP."""
    import torch
    edges = frame.copy()
    edges["Timestamp"] = edges["Timestamp"] - edges["Timestamp"].min()
    max_n_id = edges.loc[:, ["from_id", "to_id"]].to_numpy().max() + 1
    x = torch.tensor(np.ones((max_n_id, 1))).float()
    timestamps = torch.Tensor(edges["Timestamp"].to_numpy())
    y = torch.LongTensor(edges["Is Laundering"].to_numpy())
    edge_index = torch.LongTensor(edges.loc[:, ["from_id", "to_id"]].to_numpy().T)
    edge_attr = torch.tensor(edges.loc[:, EDGE_FEATURES].to_numpy()).float()
    graphs = {}
    for name, size in sizes.items():
        n = size["edges"]
        data = ofc.data_util.GraphData(x=x, y=y[:n], edge_index=edge_index[:, :n],
                                       edge_attr=edge_attr[:n], timestamps=timestamps[:n])
        # `GraphData.add_ports`, with the official port values precomputed.
        incoming = torch.from_numpy(ports[name]["in_ports"].astype(np.float32)).view(-1, 1)
        outgoing = torch.from_numpy(ports[name]["out_ports"].astype(np.float32)).view(-1, 1)
        if len(incoming) != n or len(outgoing) != n:
            raise RuntimeError(f"Port arrays do not match graph {name}")
        data.edge_attr = torch.cat([data.edge_attr, incoming, outgoing], dim=1)
        graphs[name] = data
    shared_x = ofc.data_util.z_norm(graphs["train"].x)
    for data in graphs.values():
        data.x = shared_x
        data.edge_attr = ofc.data_util.z_norm(data.edge_attr)
    return {name: ofc.data_util.create_hetero_obj(d.x, d.y, d.edge_index, d.edge_attr, d.timestamps, args)
            for name, d in graphs.items()}


def seed_indices(sizes):
    import torch
    return {name: torch.arange(size["seed_start"], size["edges"]) for name, size in sizes.items()}


def prepare(root, seed, device):
    """Data, loaders, model and optimiser in the official order of RNG use."""
    import torch
    from torch_geometric.nn import to_hetero
    ofc = official()
    args = SimpleNamespace(**OPTIONS)
    config = SimpleNamespace(**official_config())
    ofc.util.set_seed(seed)
    frame, sizes = load_edges(root)
    ports = {name: dict(np.load(inside(root, f"{INPUTS}/ports_{name}.npz"))) for name in GRAPHS}
    graphs = build_graphs(frame, sizes, ports, ofc, args)
    inds = seed_indices(sizes)
    ofc.train_util.add_arange_ids([graphs[name] for name in GRAPHS])
    transform = ofc.train_util.AddEgoIds()
    tr_loader, val_loader, test_loader = ofc.train_util.get_loaders(
        graphs["train"], graphs["val"], graphs["test_corrected"],
        inds["train"], inds["val"], inds["test_corrected"], transform, args)
    full_loader = ofc.train_util.get_loaders(
        graphs["train"], graphs["val"], graphs["test_full"],
        inds["train"], inds["val"], inds["test_full"], transform, args)[2]
    sample = next(iter(tr_loader))
    model = ofc.training.get_model(sample, config, args)
    model = to_hetero(model, graphs["test_full"].metadata(), aggr="mean")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.FloatTensor([config.w_ce1, config.w_ce2]).to(device))
    loaders = {"train": tr_loader, "val": val_loader, "test_corrected": test_loader, "test_full": full_loader}
    return SimpleNamespace(ofc=ofc, args=args, config=config, frame=frame, sizes=sizes, graphs=graphs,
                           inds=inds, loaders=loaders, model=model, optimizer=optimizer, loss_fn=loss_fn)


# ── Loops: one official training epoch; evaluation returning probabilities ────

def train_epoch(run, device):
    """Body of the official `train_hetero` for one epoch (wandb logging removed)."""
    import torch
    from sklearn.metrics import f1_score
    model, loader, inds = run.model, run.loaders["train"], run.inds["train"]
    model.train()
    preds, truths = [], []
    for batch in loader:
        run.optimizer.zero_grad()
        batch_edge_inds = inds.detach().cpu()[batch["node", "to", "node"].input_id.detach().cpu()]
        batch_edge_ids = loader.data["node", "to", "node"].edge_attr.detach().cpu()[batch_edge_inds, 0]
        mask = torch.isin(batch["node", "to", "node"].edge_attr[:, 0].detach().cpu(), batch_edge_ids)
        batch["node", "to", "node"].edge_attr = batch["node", "to", "node"].edge_attr[:, 1:]
        batch["node", "rev_to", "node"].edge_attr = batch["node", "rev_to", "node"].edge_attr[:, 1:]
        batch.to(device)
        out = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)[("node", "to", "node")]
        pred, truth = out[mask], batch["node", "to", "node"].y[mask]
        preds.append(pred.argmax(dim=-1))
        truths.append(truth)
        loss = run.loss_fn(pred, truth)
        loss.backward()
        run.optimizer.step()
    return float(f1_score(torch.cat(truths).cpu().numpy(), torch.cat(preds).cpu().numpy()))


def predict(run, name, device, seed):
    """`evaluate_hetero`, returning P(laundering) for every seed edge.

    Seed edges that neighbour sampling leaves out of their own batch are added
    back with the official code path (which the repository enables only for
    two other datasets), so every transaction in the window is scored.
    Sampling is seeded per call, so repeated evaluations are identical.
    """
    import torch
    run.model.eval()
    torch.manual_seed(seed)
    loader, inds, data = run.loaders[name], run.inds[name], run.graphs[name]
    edge_ids, probs = [], []
    with torch.no_grad():
        for batch in loader:
            batch_edge_inds = inds.detach().cpu()[batch["node", "to", "node"].input_id.detach().cpu()]
            batch_edge_ids = loader.data["node", "to", "node"].edge_attr.detach().cpu()[batch_edge_inds, 0]
            mask = torch.isin(batch["node", "to", "node"].edge_attr[:, 0].detach().cpu(), batch_edge_ids)
            missing = ~torch.isin(batch_edge_ids, batch["node", "to", "node"].edge_attr[:, 0].detach().cpu())
            if missing.sum() != 0:
                missing_ids = batch_edge_ids[missing].int()
                n_ids = batch["node"].n_id
                add_edge_index = data["node", "to", "node"].edge_index[:, missing_ids].detach().clone()
                node_mapping = {value.item(): idx for idx, value in enumerate(n_ids)}
                add_edge_index = torch.tensor([[node_mapping[v.item()] for v in row] for row in add_edge_index])
                add_edge_attr = data["node", "to", "node"].edge_attr[missing_ids, :].detach().clone()
                add_y = data["node", "to", "node"].y[missing_ids].detach().clone()
                batch["node", "to", "node"].edge_index = torch.cat((batch["node", "to", "node"].edge_index, add_edge_index), 1)
                batch["node", "to", "node"].edge_attr = torch.cat((batch["node", "to", "node"].edge_attr, add_edge_attr), 0)
                batch["node", "to", "node"].y = torch.cat((batch["node", "to", "node"].y, add_y), 0)
                mask = torch.cat((mask, torch.ones(add_y.shape[0], dtype=torch.bool)))
            ids = batch["node", "to", "node"].edge_attr[:, 0].detach().cpu()[mask]
            batch["node", "to", "node"].edge_attr = batch["node", "to", "node"].edge_attr[:, 1:]
            batch["node", "rev_to", "node"].edge_attr = batch["node", "rev_to", "node"].edge_attr[:, 1:]
            batch.to(device)
            out = run.model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)[("node", "to", "node")]
            probs.append(torch.softmax(out[mask], dim=-1)[:, 1].cpu())
            edge_ids.append(ids)
    ids = torch.cat(edge_ids).long().numpy()
    p = torch.cat(probs).numpy()
    order = np.argsort(ids, kind="stable")
    ids, p = ids[order], p[order]
    expected = inds.numpy()
    if not np.array_equal(np.unique(ids), expected):
        raise RuntimeError(f"{name}: not every seed edge was scored exactly once")
    if len(ids) != len(expected):          # a seed edge seen twice: keep its first score
        keep = np.r_[True, ids[1:] != ids[:-1]]
        ids, p = ids[keep], p[keep]
    return ids, p.astype(np.float64)


# ── Edge scores to account-window scores ─────────────────────────────────────

def labels_for(root, name, frame, sizes):
    """Receiver and involvement labels for the window's account instances."""
    if name == "val":
        table = pd.read_parquet(inside(root, VAL_TABLE))[["is_fraud_receiver"]]
        size = sizes["val"]
        window = frame.iloc[size["seed_start"]:size["edges"]]
        senders = set(window.loc[window["Is Laundering"] == 1, "src_key"])
        table["is_involved"] = np.maximum(table["is_fraud_receiver"].to_numpy(),
                                          table.index.astype(str).isin(senders).astype(np.int8))
    else:
        file = "labels.parquet" if name == "test_corrected" else "full_window_labels.parquet"
        table = pd.read_parquet(inside(root, f"{WINDOW_LABELS}/{file}"))[["is_fraud_receiver", "is_involved"]]
    table.index = table.index.astype(str)
    return table.sort_index()


def account_scores(frame, sizes, name, edge_ids, probs, labels):
    """Receiver score = max P over the window's received edges; involvement
    score = max P over received or sent edges in the window."""
    size = sizes[name]
    window = frame.iloc[size["seed_start"]:size["edges"]]
    if not np.array_equal(edge_ids, np.arange(size["seed_start"], size["edges"])):
        raise RuntimeError("Edge scores do not cover the window")
    scored = pd.DataFrame({"src": window["src_key"].to_numpy(), "dst": window["dst_key"].to_numpy(), "p": probs})
    received = scored.groupby("dst")["p"].max()
    involved = pd.concat([scored[["src", "p"]].rename(columns={"src": "account"}),
                          scored[["dst", "p"]].rename(columns={"dst": "account"})]).groupby("account")["p"].max()
    receiver_score = received.reindex(labels.index)
    if receiver_score.isna().any():
        raise RuntimeError(f"{name}: account instances without a received transaction")
    return receiver_score.to_numpy(), involved.reindex(labels.index).to_numpy()


def metrics(labels, involved, scores, involved_scores):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, s = labels.astype(int), np.asarray(scores, dtype=np.float64)
    ranked = np.argsort(-s, kind="stable")
    out = {"ap": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
           "ap_involved": float(average_precision_score(involved.astype(int), involved_scores)),
           "n": int(len(y)), "positives": int(y.sum())}
    for k in (100, 500, 1000):
        out[f"precision_at_{k}"] = float(y[ranked[:k]].sum() / k)
    return out


def edge_metrics(frame, sizes, name, probs):
    from sklearn.metrics import average_precision_score, f1_score
    size = sizes[name]
    y = frame["Is Laundering"].to_numpy()[size["seed_start"]:size["edges"]]
    return {"edge_f1_argmax": float(f1_score(y, (probs > 0.5).astype(int))),
            "edge_ap": float(average_precision_score(y, probs)), "edges": int(len(y)), "illicit": int(y.sum())}


# ── Training with resumable state ────────────────────────────────────────────

def protocol(root=ROOT, pin=None):
    pin = pin or load_pin(root)
    return json.loads(json.dumps({
        "schema": 1, "benchmark": "multignn_pna_v1", "pin_hash": json_hash(pin),
        "multignn_commit": MULTIGNN_COMMIT, "options": OPTIONS, "config": official_config(),
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "seeds": list(SEEDS),
        "selection": "validation account AP (receiver label); validation edge F1 recorded as secondary",
        "aggregation": "account score = max P(laundering) over received transactions in the window",
        "source_hash": sha256(ROOT / "src/ibm_aml/multignn_bench.py"),
    }))


def output_root(root=ROOT):
    return Path(root) / OUTPUT_SCOPE


def seed_dir(root, seed, identity):
    directory = output_root(root) / f"seed_{seed}"
    bind_directory(directory, {"experiment_hash": json_hash(identity), "seed": seed})
    return directory


def _rng_state():
    import torch
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state):
    import torch
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def train(seed, epochs, root=ROOT, pin=None, device=None, minutes=None):
    """Run up to `epochs` more epochs, or until `minutes` have passed; state is
    saved after every epoch, so a call can be repeated until training finishes."""
    import torch
    from sklearn.metrics import average_precision_score, f1_score
    from src.provenance import atomic_torch_save
    root = Path(root)
    pin = pin or load_pin(root)
    identity = protocol(root, pin)
    bind_directory(output_root(root), identity, filename="experiment.json")
    directory = seed_dir(root, seed, identity)
    status_file = directory / "train_status.json"
    if status_file.exists() and json.loads(status_file.read_text())["finished"]:
        print(f"SKIP seed {seed}: training finished", flush=True)
        return
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = prepare(root, seed, device)
    labels = labels_for(root, "val", run.frame, run.sizes)
    state_file = directory / SEED_STATE
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        run.model.load_state_dict(state["model"])
        run.optimizer.load_state_dict(state["optimizer"])
        _set_rng_state(state["rng"])
        print(f"Resumed seed {seed} after epoch {state['epoch']}", flush=True)
    else:
        state = {"epoch": 0, "history": [], "best_ap": -1.0, "best_ap_epoch": None, "best_ap_model": None,
                 "best_f1": -1.0, "best_f1_epoch": None, "best_f1_model": None, "since_best": 0}
    call_started = time.time()
    for _ in range(epochs):
        if state["epoch"] >= MAX_EPOCHS or state["since_best"] >= PATIENCE:
            break
        if minutes is not None and time.time() - call_started >= minutes * 60:
            break
        started = time.time()
        train_f1 = train_epoch(run, device)
        edge_ids, probs = predict(run, "val", device, seed)
        receiver, involved = account_scores(run.frame, run.sizes, "val", edge_ids, probs, labels)
        val_ap = float(average_precision_score(labels["is_fraud_receiver"].to_numpy(), receiver))
        y_edges = run.frame["Is Laundering"].to_numpy()[run.sizes["val"]["seed_start"]:run.sizes["val"]["edges"]]
        val_f1 = float(f1_score(y_edges, (probs > 0.5).astype(int)))
        state["epoch"] += 1
        weights = {k: v.detach().cpu().clone() for k, v in run.model.state_dict().items()}
        if val_ap > state["best_ap"]:
            state.update(best_ap=val_ap, best_ap_epoch=state["epoch"], best_ap_model=weights, since_best=0)
        else:
            state["since_best"] += 1
        if val_f1 > state["best_f1"]:
            state.update(best_f1=val_f1, best_f1_epoch=state["epoch"], best_f1_model=weights)
        seconds = time.time() - started
        state["history"].append({"epoch": state["epoch"], "train_edge_f1": train_f1, "val_account_ap": val_ap,
                                 "val_edge_f1": val_f1, "seconds": seconds})
        state.update(model=run.model.state_dict(), optimizer=run.optimizer.state_dict(), rng=_rng_state())
        atomic_torch_save(state, state_file)
        print(f"seed {seed} epoch {state['epoch']:3d}: val account AP {val_ap:.4f}  val edge F1 {val_f1:.4f}  "
              f"train edge F1 {train_f1:.4f}  ({seconds / 60:.1f} min)", flush=True)
    finished = state["epoch"] >= MAX_EPOCHS or state["since_best"] >= PATIENCE
    atomic_json(status_file, {"finished": finished, "epoch": state["epoch"], "best_ap_epoch": state["best_ap_epoch"],
                              "best_f1_epoch": state["best_f1_epoch"], "best_val_account_ap": state["best_ap"]})
    print(f"seed {seed}: {'FINISHED' if finished else 'paused'} after epoch {state['epoch']}", flush=True)


def evaluate(seed, root=ROOT, pin=None, device=None):
    """Score validation and both test windows with each selection rule's epoch."""
    import torch
    root = Path(root)
    pin = pin or load_pin(root)
    identity = protocol(root, pin)
    bind_directory(output_root(root), identity, filename="experiment.json")
    directory = seed_dir(root, seed, identity)
    results_file = directory / "results.json"
    if results_file.exists():
        print(f"SKIP seed {seed}: already evaluated", flush=True)
        return json.loads(results_file.read_text())
    status = json.loads((directory / "train_status.json").read_text())
    if not status["finished"]:
        raise RuntimeError(f"Seed {seed} has not finished training")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = prepare(root, seed, device)
    state = torch.load(directory / SEED_STATE, map_location="cpu", weights_only=False)
    results = {"seed": seed, "epochs_trained": state["epoch"], "history": state["history"],
               "best_ap_epoch": state["best_ap_epoch"], "best_f1_epoch": state["best_f1_epoch"]}
    for rule in ("best_ap", "best_f1"):
        run.model.load_state_dict(state[f"{rule}_model"])
        for name in ("val",) + TEST_WINDOWS:
            labels = labels_for(root, name, run.frame, run.sizes)
            edge_ids, probs = predict(run, name, device, seed)
            receiver, involved = account_scores(run.frame, run.sizes, name, edge_ids, probs, labels)
            results[f"{rule}/{name}"] = {**metrics(labels["is_fraud_receiver"].to_numpy(),
                                                   labels["is_involved"].to_numpy(), receiver, involved),
                                         **edge_metrics(run.frame, run.sizes, name, probs)}
            if rule == "best_ap":
                atomic_npz(directory / f"predictions_{name}.npz", account_ids=labels.index.to_numpy().astype(str),
                           scores=receiver.astype(np.float32), involved_scores=involved.astype(np.float32),
                           labels=labels["is_fraud_receiver"].to_numpy(np.int8),
                           involved=labels["is_involved"].to_numpy(np.int8),
                           edge_ids=edge_ids, edge_probs=probs.astype(np.float32))
            print(f"seed {seed} {rule:7s} {name:15s} account AP {results[f'{rule}/{name}']['ap']:.4f}  "
                  f"edge F1 {results[f'{rule}/{name}']['edge_f1_argmax']:.4f}", flush=True)
    results["completed_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json(results_file, results)
    return results


def summarize(root=ROOT, pin=None):
    root = Path(root)
    rows = []
    for seed in SEEDS:
        file = output_root(root) / f"seed_{seed}" / "results.json"
        if not file.exists():
            continue
        result = json.loads(file.read_text())
        for key, values in result.items():
            if "/" in key:
                rule, window = key.split("/")
                rows.append({"seed": seed, "rule": rule, "window": window, **values,
                             "epoch": result[f"{rule}_epoch"], "epochs_trained": result["epochs_trained"]})
    if not rows:
        raise RuntimeError("No evaluated seeds")
    frame = pd.DataFrame(rows)
    columns = ["ap", "ap_involved", "precision_at_100", "precision_at_1000", "roc_auc", "edge_f1_argmax", "edge_ap"]
    table = frame.groupby(["rule", "window"])[columns].agg(["mean", "std"])
    table.columns = ["_".join(c) for c in table.columns]
    ours = json.loads(inside(root, OUR_SUMMARY).read_text())
    reference = {r["model"]: {"ap": r["ap_mean"], "ap_involved": r["ap_involved_mean"],
                              "precision_at_100": r["precision_at_100_mean"]}
                 for r in ours["models"] if r["window"] == "corrected"}
    out = output_root(root)
    frame.to_csv(out / "per_seed_metrics.csv", index=False)
    table.to_csv(out / "summary.csv")
    atomic_json(out / "summary.json", {
        "seeds_evaluated": sorted(frame.seed.unique().tolist()), "batch_size": BATCH_SIZE,
        "multignn": json.loads(table.reset_index().to_json(orient="records")),
        "this_project_corrected_window": reference,
        "note": "Selection on validation account AP is primary. Test period previously inspected; exploratory."})
    pd.set_option("display.width", 200)
    print(f"Multi-PNA+EU (batch {BATCH_SIZE}), seeds evaluated: {sorted(frame.seed.unique().tolist())}")
    print(table[[c for c in table.columns if c.endswith("_mean")]].round(4).to_string())
    print("\nThis project on the corrected window (mean AP / AP involved / P@100):")
    for model in ("STG", "TG", "ST", "temporal", "structural", "xgboost"):
        r = reference[model]
        print(f"  {model:10s} {r['ap']:.4f} / {r['ap_involved']:.4f} / {r['precision_at_100']:.3f}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pin", "restore-inputs", "verify", "init", "train", "evaluate", "summarize"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--epochs", type=int, default=5, help="train: at most this many epochs in this call")
    parser.add_argument("--minutes", type=float, help="train: stop starting new epochs after this long")
    parser.add_argument("--revision", default="")
    parser.add_argument("--check-remote", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.action in ("train", "evaluate") and args.seed is None:
        parser.error(f"{args.action} needs --seed")
    if args.action == "pin":
        write_pin(remote_revision=resolve_revision() if args.check_remote else None)
    elif args.action == "restore-inputs":
        restore_inputs(revision=args.revision)
    elif args.action == "verify":
        verify()
    elif args.action == "init":
        bind_directory(output_root(), protocol(), filename="experiment.json")
        print("REGISTERED", output_root())
    elif args.action == "train":
        train(args.seed, args.epochs, device=args.device, minutes=args.minutes)
    elif args.action == "evaluate":
        evaluate(args.seed, device=args.device)
    else:
        summarize()


if __name__ == "__main__":
    main()
