"""
multipna_view.py
----------------
Multi-PNA+EU as the structural view of the fusion, the experiment registered in
docs/IBM_AML_MULTIPNA_FUSION.md. It runs only if the Multi-GNN benchmark met the
trigger fixed in docs/IBM_AML_MULTIGNN_BENCHMARK.md (its corrected-window mean
AP is at least the S+T+G fusion's); every step that writes checks it first.

Stage 1, export (GPU): each seed's selected benchmark checkpoint (best
validation account AP) runs the benchmark's own seeded evaluation pass over the
four windows, keeping the input of its final MLP for every transaction. Its
probabilities must reproduce the benchmark's saved predictions before anything
is kept. Each account instance a becomes

    z(a) = [h(e*); max h(e); mean h(e); logit P(e*)]        (3 x 60 + 1 = 181-d)

over the window's transactions e that a received, e* the highest-scoring one
(P(e*) is the benchmark's account score).

Stage 2, fuse: concat heads P, TP, SP, STP with the concat_reference_v1
configuration, trained on train and selected on validation only, scored on the
corrected test window (primary) and the full window.

Commands:
    restore-inputs   semantic/temporal exports and corrected-window results
    verify           trigger, identities and pinned bytes
    init             bind the output scope to this protocol
    export --seed S  Multi-PNA account embeddings for one seed
    fuse --seed S    the four fusion heads for one seed
    summarize        tables, paired contrasts with 95% CIs, registered checks
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fusion import ibm_experiment as fusion
from src.ibm_aml import multignn_bench as mb
from src.ibm_aml import window_eval as we
from src.provenance import atomic_json, atomic_npz, atomic_torch_save, bind_directory, json_hash, sha256

FINGERPRINT = mb.FINGERPRINT
STATE_REPO = mb.STATE_REPO
# v1 stopped at its reproduction gate before any embedding was kept (amendment 1);
# its scope keeps that record, so the amended protocol runs in its own scope.
RUN_NAME = "multipna_view_v2"
OUTPUT_SCOPE = os.environ.get("TRIE_MULTIPNA_OUTPUT", f"results/ibm_aml/fusion_runs/{FINGERPRINT}/{RUN_NAME}")
# The registered T4 benchmark run (amendment 2). Its loaders must be rebuilt at
# the same batch size for the evaluation pass to reproduce.
BENCHMARK_BATCH = 4096
BENCHMARK_SCOPE = f"results/ibm_aml/benchmarks/{FINGERPRINT}/multignn_pna_b{BENCHMARK_BATCH}_v1"
WINDOW_EVAL_SCOPE = f"results/ibm_aml/evaluations/{FINGERPRINT}/{we.WINDOW}"
SEEDS = mb.SEEDS
VIEW = "multipna"
SOURCE_VIEWS = ("semantic", "temporal")
WINDOWS = ("train", "val", "test_corrected", "test_full")
EVAL_WINDOWS = ("val", "test_corrected", "test_full")
TABLES = {"train": "data/processed/ibm_aml/train_accounts.parquet",
          "val": "data/processed/ibm_aml/val_accounts.parquet",
          "test_corrected": f"{mb.WINDOW_LABELS}/labels.parquet",
          "test_full": "data/processed/ibm_aml/test_accounts.parquet"}
FINAL_MLP = "mlp.0.node__to__node"      # first layer of the edge classifier, forward edges
EDGE_DIM = 60                           # [ReLU(x_src); ReLU(x_dst); edge state], 3 x 20 hidden
EMBEDDING_DIM = 3 * EDGE_DIM + 1
REPRESENTATION = {
    "edge": "input of Multi-PNA's final MLP for a forward edge: [ReLU(x_src); ReLU(x_dst); edge state] "
            "after two PNA layers with edge updates (60-d)",
    "account": "[h(e*); elementwise max; elementwise mean; logit P(e*)] over the window's transactions "
               "the account received (181-d)",
    "top_edge": "highest P(laundering); ties go to the lowest edge id",
    "probability": "P(e*), the benchmark's account score",
    "checkpoint": "best_ap_model (selected on validation account AP)",
    "pass": "the benchmark's seeded evaluation pass (multignn_bench.predict), batch 4096",
}
COMPARISONS = {"P": (VIEW,), "TP": ("temporal", VIEW), "SP": ("semantic", VIEW),
               "STP": ("semantic", "temporal", VIEW)}
CONTEXT = ("T", "TG", "STG")            # earlier heads, corrected window (window evaluation)
OWN_SCORE = "MultiPNA"                  # the benchmark's account score, no head
CONFIG = fusion.REFERENCE               # concat_reference_v1, unchanged
# Amendment 1 (2026-10-29): PNA's scatter aggregations are nondeterministic on CUDA,
# so a rerun of the same checkpoint differs by float noise (v1 measured 5.9e-5 to
# 1.15e-4 against 1e-4). A wrong checkpoint, batch size or graph moves probabilities
# by 0.01 or more, so 1e-3 still separates the two.
PROB_TOLERANCE = 1e-3
AMENDMENTS = ({"id": 1, "date": "2026-10-29",
               "change": "reproduction tolerance 1e-4 -> 1e-3; account AP of both score sets recorded",
               "reason": "CUDA scatter aggregation is nondeterministic; v1 stopped at 1.15e-4 on the full "
                         "test window (validation 9.9e-5, corrected 5.9e-5) before any embedding was kept",
               "scope": "multipna_view_v1 keeps that attempt; this protocol runs as multipna_view_v2"},)
ALERT_BUDGETS = (100, 500, 1000)
EXPORT_FILES = tuple(f"{name}.npz" for name in WINDOWS) + ("export_provenance.json",)
HEAD_FILES = ("fusion_model.pt", "results.json") + tuple(f"predictions_{name}.npz" for name in EVAL_WINDOWS)
TRIGGER = {"statement": "Multi-PNA+EU's mean corrected-window account AP (best_ap rule, evaluated seeds) "
                        "is at least the S+T+G fusion's, as registered in the benchmark protocol.",
           "benchmark_summary": f"{BENCHMARK_SCOPE}/summary.json", "reference_summary": mb.OUR_SUMMARY}
ANCHOR = {"id": "A1", "ratio": 0.95,
          "statement": "Validation only: the five-seed mean validation AP of the P head is at least 0.95 "
                       "times the mean validation account AP of Multi-PNA's own score. If it fails, "
                       "temporal is said to add only if C1 and C5 both have intervals above zero."}
CONTRASTS = (
    ("C1", "TP", "P", "temporal contribution over the Multi-PNA view (primary)"),
    ("C2", "STP", "TP", "semantic contribution given temporal and Multi-PNA"),
    ("C3", "SP", "P", "semantic contribution over the Multi-PNA view"),
    ("C4", "STP", "P", "joint semantic and temporal contribution"),
    ("C5", "TP", OWN_SCORE, "temporal fusion over the benchmark's own account score"),
    ("C6", "TP", "TG", "Multi-PNA in place of GATv2, with temporal"),
    ("C7", "STP", "STG", "Multi-PNA in place of GATv2, with semantic and temporal"),
)
PREDICTIONS = ({"id": "R1", "contrast": "C2", "window": "test_corrected",
                "statement": "S+T+P minus T+P on the corrected window has a paired 95% CI that "
                             "includes zero (GATv2: S+T+G minus T+G +0.0025, CI -0.016 to +0.021)."},)
SOURCE_FILES = ("src/ibm_aml/multipna_view.py", "src/fusion/ibm_experiment.py", "src/fusion/train_fusion.py",
                "src/fusion/train_fusion_v2.py", "src/fusion/train_fusion_v3.py", "src/ibm_aml/window_eval.py",
                "src/provenance.py", "src/semantic_encoder/training/evaluate.py")


def inside(root, relative):
    return mb.inside(root, relative)


def output_root(root=ROOT):
    return Path(root) / OUTPUT_SCOPE


# ── Trigger and upstream identities ──────────────────────────────────────────

def trigger(root=ROOT):
    """The registered condition, read from the benchmark and window-evaluation summaries."""
    path = inside(root, f"{BENCHMARK_SCOPE}/summary.json")
    if not path.is_file():
        raise RuntimeError("No benchmark summary; run `multignn_bench summarize` after its last seed.")
    summary = json.loads(path.read_text(encoding="utf-8"))
    ours = json.loads(inside(root, mb.OUR_SUMMARY).read_text(encoding="utf-8"))
    multipna = next(r["ap_mean"] for r in summary["multignn"]
                    if r["rule"] == "best_ap" and r["window"] == "test_corrected")
    stg = next(r["ap_mean"] for r in ours["models"] if r["window"] == "corrected" and r["model"] == "STG")
    return {"multipna_ap": float(multipna), "stg_ap": float(stg),
            "seeds_evaluated": summary["seeds_evaluated"], "met": bool(multipna >= stg)}


def require_trigger(root=ROOT):
    result = trigger(root)
    if not result["met"]:
        raise RuntimeError(f"Not triggered: Multi-PNA+EU corrected-window AP {result['multipna_ap']:.4f} is "
                           f"below S+T+G's {result['stg_ap']:.4f}. The benchmark protocol then reports S+T+G "
                           "as ahead, and this experiment does not run.")
    return result


def benchmark_identity(root=ROOT):
    path = inside(root, f"{BENCHMARK_SCOPE}/experiment.json")
    if not path.is_file():
        raise RuntimeError(f"Restore the benchmark run first: {BENCHMARK_SCOPE}")
    return json.loads(path.read_text(encoding="utf-8"))


def evaluated_seeds(root=ROOT):
    """Benchmark seeds with a final evaluation, each bound to the benchmark protocol."""
    identity = benchmark_identity(root)
    seeds = []
    for seed in SEEDS:
        directory = inside(root, f"{BENCHMARK_SCOPE}/seed_{seed}")
        if not (directory / "results.json").is_file():
            continue
        bound = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
        if bound != {"experiment_hash": json_hash(identity), "seed": seed}:
            raise RuntimeError(f"Benchmark seed {seed} is not bound to the benchmark protocol")
        seeds.append(seed)
    return seeds


def check_benchmark_code(root, pin):
    """The benchmark's recorded protocol must be the one this code computes."""
    if mb.BATCH_SIZE != BENCHMARK_BATCH:
        raise RuntimeError(f"Set TRIE_MULTIGNN_BATCH={BENCHMARK_BATCH}: the evaluation pass must rebuild "
                           "the benchmark's loaders exactly.")
    if mb.protocol(root, pin) != benchmark_identity(root):
        raise RuntimeError("The benchmark run was registered under a different protocol than this code computes")


def fusion_manifest(root=ROOT):
    manifest = fusion.load_manifest(root)
    if manifest["input_fingerprint"] != FINGERPRINT:
        raise RuntimeError("Fusion inputs are not the clean_v1 encoders")
    return manifest


def source_paths(manifest):
    """Pinned semantic/temporal exports, encoder records and account tables, every seed."""
    return sorted({rel for seed in SEEDS for rel in fusion.seed_paths(manifest, seed, SOURCE_VIEWS)})


def window_eval_identity(root=ROOT):
    return we.protocol(root, we.load_pin(root))


def window_paths():
    """Corrected-window S/T embeddings and earlier heads, with their completion records."""
    paths = []
    for seed in SEEDS:
        for kind, names in (("models", SOURCE_VIEWS), ("fusion", CONTEXT)):
            for name in names:
                paths += [f"{WINDOW_EVAL_SCOPE}/{kind}/{name}/seed_{seed}/{file}"
                          for file in ("predictions.npz", "reference_check.json", "complete.json")]
    return paths


def window_result(root, kind, name, seed, window_hash):
    """One verified window-evaluation result (its completion record binds the protocol)."""
    key = "model" if kind == "models" else "comparison"
    directory = inside(root, f"{WINDOW_EVAL_SCOPE}/{kind}/{name}/seed_{seed}")
    if not we.completed(directory, {"experiment_hash": window_hash, key: name, "seed": seed},
                        ["predictions.npz", "reference_check.json"]):
        raise RuntimeError(f"Corrected-window result missing: {directory}. Run restore-inputs.")
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


# ── Protocol ─────────────────────────────────────────────────────────────────

def protocol(root=ROOT):
    return json.loads(json.dumps({
        "schema": 1, "experiment": RUN_NAME, "input_fingerprint": FINGERPRINT,
        "benchmark_scope": BENCHMARK_SCOPE, "benchmark_identity_hash": json_hash(benchmark_identity(root)),
        "fusion_inputs_hash": json_hash(fusion_manifest(root)),
        "window_eval_identity_hash": json_hash(window_eval_identity(root)),
        "seeds": list(SEEDS), "windows": list(WINDOWS), "representation": REPRESENTATION,
        "embedding_dim": EMBEDDING_DIM, "prob_tolerance": PROB_TOLERANCE, "amendments": AMENDMENTS,
        "comparisons": COMPARISONS, "context": list(CONTEXT), "strategy": "concat",
        "config": asdict(CONFIG), "scaler_policy": fusion.SCALER_POLICY,
        "trigger": TRIGGER, "anchor": ANCHOR, "contrasts": CONTRASTS, "predictions": PREDICTIONS,
        "source_hashes": {rel: sha256(ROOT / rel) for rel in SOURCE_FILES},
        "selection": "validation AP only; the validation F1 threshold is reused on both test windows",
        "test_status": "test period inspected before; exploratory",
    }))


def prepare(root=ROOT):
    """Check the trigger, then bind the output scope to this protocol."""
    require_trigger(root)
    identity = protocol(root)
    bind_directory(output_root(root), identity, filename="experiment.json")
    return identity


# ── Stage 1: Multi-PNA account embeddings ────────────────────────────────────

def window_tables(root, frame, sizes):
    """Account tables for the four windows; edge labels must reproduce each one."""
    tables = {}
    for name in WINDOWS:
        table = pd.read_parquet(inside(root, TABLES[name]))[["is_fraud_receiver"]]
        table.index = table.index.astype(str)
        if not table.index.is_unique:
            raise RuntimeError(f"{name}: duplicate account ids")
        table = table.reindex(np.sort(table.index.to_numpy()))
        size = sizes[name]
        window = frame.iloc[size["seed_start"]:size["edges"]]
        derived = window.groupby("dst_key")["Is Laundering"].max()
        derived.index = derived.index.astype(str)
        found = derived.reindex(table.index)
        if found.isna().any():
            raise RuntimeError(f"{name}: account instances without a received transaction")
        if not np.array_equal(found.to_numpy().astype(np.int8), table["is_fraud_receiver"].to_numpy().astype(np.int8)):
            raise RuntimeError(f"Edge labels do not reproduce the {name} account labels")
        tables[name] = table
    return tables


def edge_representations(run, name, device, seed):
    """`multignn_bench.predict`, line for line, also keeping each seed edge's
    log-odds and the input of the final MLP (captured by a forward hook)."""
    import torch
    captured = []
    handle = run.model.get_submodule(FINAL_MLP).register_forward_hook(
        lambda module, inputs, output: captured.append(inputs[0].detach()))
    try:
        run.model.eval()
        torch.manual_seed(seed)
        loader, inds, data = run.loaders[name], run.inds[name], run.graphs[name]
        edge_ids, probs, logodds, reps = [], [], [], []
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
                captured.clear()
                out = run.model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)[("node", "to", "node")]
                if len(captured) != 1 or captured[0].shape != (out.shape[0], EDGE_DIM):
                    raise RuntimeError(f"Expected one {EDGE_DIM}-d final-MLP input per forward edge")
                selected = out[mask]
                probs.append(torch.softmax(selected, dim=-1)[:, 1].cpu())
                logodds.append((selected[:, 1] - selected[:, 0]).cpu())
                reps.append(captured[0][mask].cpu())
                edge_ids.append(ids)
    finally:
        handle.remove()
    ids = torch.cat(edge_ids).long().numpy()
    p, lo, h = torch.cat(probs).numpy(), torch.cat(logodds).numpy(), torch.cat(reps).numpy()
    order = np.argsort(ids, kind="stable")
    ids, p, lo, h = ids[order], p[order], lo[order], h[order]
    expected = inds.numpy()
    if not np.array_equal(np.unique(ids), expected):
        raise RuntimeError(f"{name}: not every seed edge was scored exactly once")
    if len(ids) != len(expected):          # a seed edge seen twice: keep its first pass, as predict does
        keep = np.r_[True, ids[1:] != ids[:-1]]
        ids, p, lo, h = ids[keep], p[keep], lo[keep], h[keep]
    return ids, p.astype(np.float64), lo.astype(np.float64), h.astype(np.float32)


def account_embeddings(frame, size, accounts, edge_ids, probs, logodds, reps):
    """z(a) = [h(e*); max h; mean h; logit P(e*)] over the window's edges a received.

    Mirrors `multignn_bench.account_scores`: receivers outside `accounts` are
    ignored and every account must have received an edge. e* is the
    highest-probability edge, the lowest edge id among ties, so P(e*) is the
    benchmark's account score. Returns embeddings, scores and edge counts.
    """
    if not np.array_equal(edge_ids, np.arange(size["seed_start"], size["edges"])):
        raise RuntimeError("Edge representations do not cover the window")
    dst = frame["dst_key"].to_numpy()[size["seed_start"]:size["edges"]].astype(str)
    position = pd.Index(accounts).get_indexer(dst)
    order = np.argsort(position, kind="stable")                    # by account, then edge id
    order = order[np.searchsorted(position[order], 0):]            # receivers outside the table
    owner = position[order]
    counts = np.bincount(owner, minlength=len(accounts))
    if (counts == 0).any():
        raise RuntimeError("Account instances without a received transaction")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    p = probs[order]
    score = np.maximum.reduceat(p, starts)
    hits = np.flatnonzero(p == np.repeat(score, counts))
    top = hits[np.concatenate([[True], owner[hits][1:] != owner[hits][:-1]])]
    if len(top) != len(accounts):
        raise RuntimeError("Could not identify each account's top edge")
    h = reps[order]
    embedding = np.concatenate([
        h[top],
        np.maximum.reduceat(h, starts, axis=0),
        (np.add.reduceat(h, starts, axis=0, dtype=np.float64) / counts[:, None]).astype(np.float32),
        logodds[order][top][:, None].astype(np.float32),
    ], axis=1).astype(np.float32)
    return embedding, score, counts


def reproduction(saved_path, edge_ids, probs, accounts, scores):
    """Edge and account probabilities against the benchmark's saved predictions.
    The account AP of both score sets is recorded to show what the float noise
    does to the metric; only the probabilities gate."""
    from sklearn.metrics import average_precision_score
    with np.load(saved_path, allow_pickle=False) as saved:
        if not np.array_equal(saved["edge_ids"], edge_ids):
            raise RuntimeError(f"Edges differ from the benchmark's saved predictions: {saved_path}")
        edge_diff = float(np.abs(saved["edge_probs"].astype(np.float64) - probs).max())
        index = saved["account_ids"].astype(str)
        reference = pd.Series(saved["scores"].astype(np.float64), index=index)
        labels = pd.Series(saved["labels"].astype(int), index=index)
    ours = pd.Series(np.asarray(scores, dtype=np.float64), index=accounts)
    shared = ours.index.intersection(reference.index)
    account_diff = float(np.abs(ours[shared].to_numpy() - reference[shared].to_numpy()).max())
    check = {"edges": int(len(edge_ids)), "max_abs_edge_prob_diff": edge_diff,
             "accounts": int(len(accounts)), "accounts_compared": int(len(shared)),
             "max_abs_account_score_diff": account_diff, "tolerance": PROB_TOLERANCE}
    if 0 < labels[shared].sum() < len(shared):
        check["ap_recomputed"] = float(average_precision_score(labels[shared], ours[shared]))
        check["ap_saved"] = float(average_precision_score(labels[shared], reference[shared]))
    if edge_diff > PROB_TOLERANCE or account_diff > PROB_TOLERANCE or len(shared) != len(accounts):
        raise RuntimeError(f"Did not reproduce the benchmark's predictions: {check}")
    return check


def export_dir(root, seed):
    return output_root(root) / "embeddings" / VIEW / f"seed_{seed}"


def export(seed, root=ROOT, pin=None, device=None):
    """Account embeddings for one seed, after reproducing the benchmark's predictions."""
    import torch
    root = Path(root)
    pin = pin or mb.load_pin(root)
    experiment = prepare(root)
    check_benchmark_code(root, pin)
    if seed not in evaluated_seeds(root):
        raise RuntimeError(f"Benchmark seed {seed} has not been evaluated")
    identity = {"experiment_hash": json_hash(experiment), "stage": "export", "seed": seed}
    directory = export_dir(root, seed)
    bind_directory(directory, identity)
    if we.completed(directory, identity, EXPORT_FILES):
        print(f"SKIP verified completed export seed {seed}", flush=True)
        return
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = mb.prepare(root, seed, device)
    tables = window_tables(root, run.frame, run.sizes)       # before any GPU pass
    source = inside(root, f"{BENCHMARK_SCOPE}/seed_{seed}")
    state = torch.load(source / mb.SEED_STATE, map_location="cpu", weights_only=False)
    run.model.load_state_dict(state["best_ap_model"])
    checks, counts_by_window = {}, {}
    for name in EVAL_WINDOWS + ("train",):                    # reproduce first, then the long pass
        started = time.time()
        ids, probs, logodds, reps = edge_representations(run, name, device, seed)
        accounts = tables[name].index.to_numpy().astype(str)      # never an object array
        embedding, score, counts = account_embeddings(run.frame, run.sizes[name], accounts, ids, probs, logodds, reps)
        del reps
        if name in EVAL_WINDOWS:
            checks[name] = reproduction(source / f"predictions_{name}.npz", ids, probs, accounts, score)
        labels = tables[name]["is_fraud_receiver"].to_numpy(np.int8)
        atomic_npz(directory / f"{name}.npz", account_ids=accounts, embeddings=embedding,
                   probs=score.astype(np.float32), labels=labels, received=counts.astype(np.int64))
        counts_by_window[name] = {"accounts": int(len(accounts)), "positives": int(labels.sum()),
                                  "edges": int(len(ids))}
        print(f"seed {seed} {name:15s} {len(accounts):,} accounts x {embedding.shape[1]}"
              + (f"  reproduction {checks[name]['max_abs_edge_prob_diff']:.1e}"
                 f" (AP {checks[name].get('ap_recomputed', float('nan')):.5f}"
                 f" vs saved {checks[name].get('ap_saved', float('nan')):.5f})" if name in checks else "")
              + f"  ({(time.time() - started) / 60:.1f} min)", flush=True)
    atomic_json(directory / "export_provenance.json", {
        "seed": seed, "benchmark_scope": BENCHMARK_SCOPE,
        "benchmark_identity_hash": json_hash(benchmark_identity(root)),
        "checkpoint": "best_ap_model", "best_ap_epoch": state["best_ap_epoch"], "epochs_trained": state["epoch"],
        "training_state_sha256": sha256(source / mb.SEED_STATE),
        "benchmark_results_sha256": sha256(source / "results.json"),
        "representation": REPRESENTATION, "embedding_dim": EMBEDDING_DIM,
        "reproduction": checks, "windows": counts_by_window,
        "device": str(device), "torch": torch.__version__,
        "completed_at": datetime.now(timezone.utc).isoformat()})
    we.finish(directory, identity, EXPORT_FILES)
    print(f"COMPLETE export seed {seed}", flush=True)


# ── Stage 2: fusion heads ────────────────────────────────────────────────────

def load_export(root, experiment_hash, seed):
    directory = export_dir(root, seed)
    if not we.completed(directory, {"experiment_hash": experiment_hash, "stage": "export", "seed": seed},
                        EXPORT_FILES):
        raise RuntimeError(f"Run `export --seed {seed}` first")
    out = {}
    for name in WINDOWS:
        with np.load(directory / f"{name}.npz", allow_pickle=False) as data:
            out[name] = {k: data[k] for k in ("account_ids", "embeddings", "probs", "labels")}
        X = out[name]["embeddings"]
        if X.shape != (len(out[name]["account_ids"]), EMBEDDING_DIM) or not np.isfinite(X).all():
            raise RuntimeError(f"Invalid Multi-PNA embeddings: seed {seed} {name}")
    return out


def load_views(root, experiment, seed):
    """Every view, row-aligned in each of the four windows."""
    source = fusion.load_seed(root, fusion_manifest(root), seed, SOURCE_VIEWS)
    window_hash = json_hash(window_eval_identity(root))
    corrected = {view: window_result(root, "models", view, seed, window_hash) for view in SOURCE_VIEWS}
    exported = load_export(root, json_hash(experiment), seed)
    data = {}
    for name in WINDOWS:
        ids, labels = exported[name]["account_ids"].astype(str), exported[name]["labels"].astype(np.int8)
        if name == "test_corrected":
            rows = [(corrected[v]["account_ids"], corrected[v]["labels"]) for v in SOURCE_VIEWS]
            views = {v: corrected[v]["embeddings"].astype(np.float32) for v in SOURCE_VIEWS}
        else:
            split = source["test" if name == "test_full" else name]
            rows = [(split["account_ids"], split["y"])]
            views = dict(zip(SOURCE_VIEWS, split["X"]))
        for other_ids, other_labels in rows:
            if (not np.array_equal(np.asarray(other_ids).astype(str), ids)
                    or not np.array_equal(np.asarray(other_labels).astype(np.int8), labels)):
                raise RuntimeError(f"Views disagree on accounts or labels: seed {seed} {name}")
        views[VIEW] = exported[name]["embeddings"].astype(np.float32)
        data[name] = {"views": views, "y": labels.astype(np.float32), "account_ids": ids}
    return data


def head_dir(root, comparison, seed):
    return output_root(root) / "heads" / comparison / f"seed_{seed}"


def train_head(root, experiment, seed, comparison, data, device):
    import torch
    from src.fusion.train_fusion import ViewScaler
    from src.fusion.train_fusion_v3 import _predict, build_model, train_one
    views = COMPARISONS[comparison]
    identity = {"experiment_hash": json_hash(experiment), "stage": "head", "comparison": comparison,
                "seed": seed, "views": list(views)}
    directory = head_dir(root, comparison, seed)
    bind_directory(directory, identity)
    if we.completed(directory, identity, HEAD_FILES):
        print(f"SKIP verified completed head {comparison}/seed_{seed}", flush=True)
        return None
    # Views of different widths are concatenated before the scaler. The scaler is
    # per dimension, so this equals scaling each view and then concatenating.
    bounds = np.cumsum([0] + [data["train"]["views"][v].shape[1] for v in views])
    joined = {name: np.concatenate([data[name]["views"][v] for v in views], axis=1) for name in WINDOWS}
    name = "+".join(views)
    split_data = {split: {"X": [joined[window]], "y": data[window]["y"], "account_ids": data[window]["account_ids"]}
                  for split, window in (("train", "train"), ("val", "val"), ("test", "test_corrected"))}
    # An incomplete head is restarted from its seed; its identity is already bound.
    metrics = train_one("concat", seed, split_data, CONFIG, device, directory, views=(name,), overwrite=True)
    del split_data
    checkpoint = torch.load(directory / "fusion_model.pt", map_location="cpu", weights_only=False)
    scaler = ViewScaler(joined["train"])
    saved = checkpoint["scalers"][name]
    if not np.array_equal(saved["mean"], scaler.mean) or not np.array_equal(saved["std"], scaler.std):
        raise RuntimeError("Saved scaler disagrees with the training-only fit")
    saved.update({"constant": scaler.constant, "threshold": scaler.threshold})
    checkpoint.update({"scaler_policy": fusion.SCALER_POLICY, "identity": identity,
                       "view_columns": {v: [int(bounds[i]), int(bounds[i + 1])] for i, v in enumerate(views)}})
    model = build_model("concat", joined["train"].shape[1], 1, list(CONFIG.hidden_dims), CONFIG.dropout).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    threshold = metrics["val_threshold"]
    recorded = {"val": metrics["val_pr_auc"], "test_corrected": metrics["test_pr_auc"]}
    results = {k: v for k, v in metrics.items() if not k.startswith("test_")}
    diagnostics = {v: {"constant_dimensions": int(scaler.constant[bounds[i]:bounds[i + 1]].sum()),
                       "max_abs_scaled": {}} for i, v in enumerate(views)}
    for window in WINDOWS:
        scaled = scaler(joined[window])
        for i, v in enumerate(views):
            diagnostics[v]["max_abs_scaled"][window] = float(np.abs(scaled[:, bounds[i]:bounds[i + 1]]).max())
        if window == "train":
            continue
        probs = _predict(model, [scaled], device)
        if not np.isfinite(probs).all():
            raise RuntimeError("Nonfinite head probabilities")
        y = data[window]["y"].astype(np.int8)
        measured = fusion.compute_metrics(y, probs, threshold)
        if window in recorded and abs(measured["pr_auc"] - recorded[window]) > 1e-6:
            raise RuntimeError("Reloaded fusion head does not reproduce its AP")
        results.update({f"{window}_{k}": v for k, v in {**measured, **fusion.alert_metrics(y, probs)}.items()})
        atomic_npz(directory / f"predictions_{window}.npz", account_ids=data[window]["account_ids"],
                   labels=y, probs=probs.astype(np.float32))
    results.update({"comparison": comparison, "identity": identity, "view_columns": checkpoint["view_columns"],
                    "scaler_policy": fusion.SCALER_POLICY, "scaler_diagnostics": diagnostics,
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                    "metric_definition": "pr_auc is sklearn average_precision_score",
                    "runtime": {"python": sys.version.split()[0], "torch": torch.__version__,
                                "numpy": np.__version__, "device": str(device),
                                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None}})
    atomic_torch_save(checkpoint, directory / "fusion_model.pt")
    atomic_json(directory / "results.json", results)
    we.finish(directory, identity, HEAD_FILES)
    print(f"COMPLETE head {comparison}/seed_{seed}: validation AP {results['val_pr_auc']:.4f}", flush=True)
    return results


def fuse(seed, root=ROOT, device=None):
    import torch
    root = Path(root)
    experiment = prepare(root)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = None
    for comparison in COMPARISONS:
        if data is None and not we.completed(head_dir(root, comparison, seed), {
                "experiment_hash": json_hash(experiment), "stage": "head", "comparison": comparison,
                "seed": seed, "views": list(COMPARISONS[comparison])}, HEAD_FILES):
            data = load_views(root, experiment, seed)
        train_head(root, experiment, seed, comparison, data, device)


# ── Summary ──────────────────────────────────────────────────────────────────

def rank_metrics(labels, probs, involved=None):
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels, probs = np.asarray(labels).astype(int), np.asarray(probs, dtype=np.float64)
    out = {"ap": float(average_precision_score(labels, probs)), "roc_auc": float(roc_auc_score(labels, probs)),
           "n": int(len(labels)), "positives": int(labels.sum())}
    if involved is not None:
        out["ap_involved"] = float(average_precision_score(np.asarray(involved).astype(int), probs))
    ranked = np.argsort(-probs, kind="stable")
    for k in ALERT_BUDGETS:
        hits = int(labels[ranked[:k]].sum())
        out[f"precision_at_{k}"] = hits / min(k, len(labels))
        out[f"recall_at_{k}"] = hits / max(int(labels.sum()), 1)
    return out


def paired(deltas):
    """Mean, sample SD, positive seeds and a paired t 95% interval over seeds."""
    from scipy import stats
    d = np.asarray(deltas, dtype=np.float64)
    out = {"n_seeds": int(len(d)), "mean_delta_ap": float(d.mean()), "positive_seeds": int((d > 0).sum())}
    if len(d) < 2:
        return {**out, "sd": None, "ci95_low": None, "ci95_high": None, "verdict": "insufficient seeds"}
    sd = float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d)))
    low, high = out["mean_delta_ap"] - half, out["mean_delta_ap"] + half
    verdict = "adds" if low > 0 else "hurts" if high < 0 else "not detected"
    return {**out, "sd": sd, "ci95_low": low, "ci95_high": high, "verdict": verdict}


def summarize(root=ROOT):
    root = Path(root)
    experiment = prepare(root)
    experiment_hash = json_hash(experiment)
    seeds = evaluated_seeds(root)
    missing = [f"export/{seed}" for seed in seeds if not we.completed(
        export_dir(root, seed), {"experiment_hash": experiment_hash, "stage": "export", "seed": seed}, EXPORT_FILES)]
    missing += [f"{comparison}/{seed}" for seed in seeds for comparison, views in COMPARISONS.items()
                if not we.completed(head_dir(root, comparison, seed),
                                    {"experiment_hash": experiment_hash, "stage": "head", "comparison": comparison,
                                     "seed": seed, "views": list(views)}, HEAD_FILES)]
    if not seeds or missing:
        raise RuntimeError(f"Experiment incomplete: {missing or 'no evaluated benchmark seeds'}")
    involved = {"val": None}
    for window, file in (("test_corrected", "labels.parquet"), ("test_full", "full_window_labels.parquet")):
        table = pd.read_parquet(inside(root, f"{mb.WINDOW_LABELS}/{file}"))
        table.index = table.index.astype(str)
        involved[window] = table["is_involved"]
    window_hash = json_hash(window_eval_identity(root))
    rows = []

    def add(model, seed, window, ids, labels, probs):
        extra = None
        if involved[window] is not None:
            extra = involved[window].reindex(np.asarray(ids).astype(str))
            if extra.isna().any():
                raise RuntimeError(f"Unlabelled accounts in {model}/{seed}/{window}")
            extra = extra.to_numpy()
        rows.append({"model": model, "seed": seed, "window": window, **rank_metrics(labels, probs, extra)})

    for seed in seeds:
        for comparison in COMPARISONS:
            for window in EVAL_WINDOWS:
                with np.load(head_dir(root, comparison, seed) / f"predictions_{window}.npz") as data:
                    add(comparison, seed, window, data["account_ids"], data["labels"], data["probs"])
        exported = load_export(root, experiment_hash, seed)
        for window in EVAL_WINDOWS:
            e = exported[window]
            add(OWN_SCORE, seed, window, e["account_ids"], e["labels"], e["probs"])
        for comparison in CONTEXT:
            c = window_result(root, "fusion", comparison, seed, window_hash)
            add(comparison, seed, "test_corrected", c["account_ids"], c["labels"], c["probs"])

    frame = pd.DataFrame(rows)
    columns = [c for c in frame.columns if c not in ("model", "seed", "window")]
    table = frame.groupby(["window", "model"], sort=False)[columns].agg(["mean", "std"])
    table.columns = ["_".join(c) for c in table.columns]
    contrasts = []
    for window in ("test_corrected", "test_full", "val"):
        values = frame[frame.window == window].pivot(index="seed", columns="model", values="ap")
        for cid, left, right, meaning in CONTRASTS:
            if left in values and right in values:
                delta = (values[left] - values[right]).loc[seeds]
                contrasts.append({"id": cid, "window": window, "comparison": f"{left} - {right}", "meaning": meaning,
                                  **paired(delta.to_numpy()),
                                  "per_seed": {str(s): float(v) for s, v in delta.items()}})
    val = frame[frame.window == "val"].groupby("model")["ap"].mean()
    anchor = {**ANCHOR, "p_head_val_ap": float(val["P"]), "own_score_val_ap": float(val[OWN_SCORE]),
              "passed": bool(val["P"] >= ANCHOR["ratio"] * val[OWN_SCORE])}

    def find(cid, window):
        return next(c for c in contrasts if c["id"] == cid and c["window"] == window)

    outcome = []
    for prediction in PREDICTIONS:
        contrast = find(prediction["contrast"], prediction["window"])
        passed = None if contrast["verdict"] == "insufficient seeds" else contrast["verdict"] == "not detected"
        outcome.append({**prediction, "verdict": contrast["verdict"], "passed": passed})
    primary, fallback = find("C1", "test_corrected"), find("C5", "test_corrected")
    if primary["verdict"] == "adds" and not anchor["passed"]:
        temporal = "adds" if fallback["verdict"] == "adds" else "not detected"
    else:
        temporal = primary["verdict"]
    conclusion = {"temporal_contribution": temporal, "rule": "C1 on the corrected window; C5 must agree if A1 failed"}

    out = output_root(root)
    frame.to_csv(out / "per_seed_metrics.csv", index=False)
    table.to_csv(out / "summary.csv")
    pd.DataFrame([{k: v for k, v in c.items() if k != "per_seed"} for c in contrasts]).to_csv(
        out / "contrasts.csv", index=False)
    atomic_json(out / "summary.json", {
        "seeds": seeds, "trigger": trigger(root),
        "models": json.loads(table.reset_index().to_json(orient="records")),
        "contrasts": contrasts, "anchor": anchor, "predictions": outcome, "conclusion": conclusion,
        "note": ("Selection on validation only. CIs are paired t intervals over optimisation seeds, not "
                 "independent datasets. The test period was inspected before; results are exploratory.")})
    pd.set_option("display.width", 200)
    order = [m for m in (*COMPARISONS, OWN_SCORE, *CONTEXT) if m in set(frame.model)]
    view = table.reset_index().pivot(index="model", columns="window", values="ap_mean").reindex(order)
    print(f"Mean AP over seeds {seeds} (test_corrected is primary)")
    print(view[[w for w in EVAL_WINDOWS if w in view]].round(4).to_string())
    print("\nPaired AP contrasts (mean, 95% CI, positive seeds)")
    for c in contrasts:
        ci = "n/a" if c["ci95_low"] is None else f"[{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]"
        print(f"  {c['id']} {c['window']:15s} {c['comparison']:18s} {c['mean_delta_ap']:+.4f} {ci:>20s} "
              f"{c['positive_seeds']}/{c['n_seeds']}  {c['verdict']}")
    print(f"\nA1 (validation): P head {anchor['p_head_val_ap']:.4f} vs own score {anchor['own_score_val_ap']:.4f}"
          f" -> {'PASSED' if anchor['passed'] else 'FAILED'}")
    for item in outcome:
        status = "UNDETERMINED" if item["passed"] is None else "PASSED" if item["passed"] else "FAILED"
        print(f"{item['id']}: {status} ({item['verdict']})")
    print(f"Temporal contribution over Multi-PNA: {temporal}")
    return out


# ── Inputs ───────────────────────────────────────────────────────────────────

def restore_inputs(root=ROOT, revision=""):
    """S/T exports from their pinned revision, then the corrected-window results
    from one immutable state revision; every file is checked byte for byte."""
    from huggingface_hub import hf_hub_download
    root = Path(root)
    manifest = fusion_manifest(root)
    fusion.restore_inputs(root, {**manifest, "files": {rel: manifest["files"][rel] for rel in source_paths(manifest)}})
    resolved = mb.resolve_revision(revision)
    remote = mb.remote_manifest(resolved)
    paths = window_paths()
    absent = [rel for rel in paths if rel not in remote]
    if absent:
        raise RuntimeError(f"Revision {resolved} lacks {len(absent)} corrected-window files (first: {absent[0]})")
    for index, rel in enumerate(paths, 1):
        entry, target = remote[rel], inside(root, rel)
        if target.exists():
            if target.stat().st_size != entry["size"] or sha256(target) != entry["sha256"]:
                raise RuntimeError(f"Local file differs from the backup; inspect it, do not overwrite: {rel}")
            continue
        cached = Path(hf_hub_download(STATE_REPO, rel, repo_type="dataset", revision=resolved))
        if cached.stat().st_size != entry["size"] or sha256(cached) != entry["sha256"]:
            raise RuntimeError(f"Download checksum mismatch: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".multipna.tmp")
        try:
            shutil.copyfile(cached, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Restored {index}/{len(paths)}: {rel}", flush=True)
    atomic_json(root / ".multipna_inputs.json",
                {"repo": STATE_REPO, "revision": resolved, "source_revision": manifest["revision"]})
    print(f"INPUTS RESTORED: S/T exports @{manifest['revision'][:12]}, corrected-window results @{resolved}", flush=True)
    return resolved


def verify(root=ROOT, pin=None):
    root = Path(root)
    pin = pin or mb.load_pin(root)
    result = require_trigger(root)
    print(f"Trigger met: Multi-PNA+EU {result['multipna_ap']:.4f} >= S+T+G {result['stg_ap']:.4f} "
          f"(seeds {result['seeds_evaluated']})")
    check_benchmark_code(root, pin)
    seeds = evaluated_seeds(root)
    for seed in seeds:
        for name in (mb.SEED_STATE,) + tuple(f"predictions_{w}.npz" for w in EVAL_WINDOWS):
            if not inside(root, f"{BENCHMARK_SCOPE}/seed_{seed}/{name}").is_file():
                raise RuntimeError(f"Benchmark seed {seed} lacks {name}")
    print(f"Benchmark protocol and evaluated seeds verified: {seeds}")
    manifest = fusion_manifest(root)
    for rel in source_paths(manifest):
        fusion.check_file(root, rel, manifest["files"][rel])
    print(f"Pinned semantic/temporal inputs verified: {len(source_paths(manifest))} files")
    window_hash = json_hash(window_eval_identity(root))
    for seed in seeds:
        for kind, names in (("models", SOURCE_VIEWS), ("fusion", CONTEXT)):
            key = "model" if kind == "models" else "comparison"
            for name in names:
                directory = inside(root, f"{WINDOW_EVAL_SCOPE}/{kind}/{name}/seed_{seed}")
                if not we.completed(directory, {"experiment_hash": window_hash, key: name, "seed": seed},
                                    ["predictions.npz", "reference_check.json"]):
                    raise RuntimeError(f"Corrected-window result missing: {directory}")
    print("Corrected-window results verified against the window-evaluation protocol")
    print("MULTIPNA VIEW INPUTS VERIFIED")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["restore-inputs", "verify", "init", "export", "fuse", "summarize"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--revision", default="", help="restore-inputs: state revision; empty resolves main once")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.action in ("export", "fuse") and args.seed is None:
        parser.error(f"{args.action} needs --seed")
    if args.action == "restore-inputs":
        restore_inputs(revision=args.revision)
    elif args.action == "verify":
        verify()
    elif args.action == "init":
        prepare()
        print("REGISTERED", output_root())
    elif args.action == "export":
        from src.ibm_aml import multignn_progress
        multignn_progress.install()      # progress lines; batches are unchanged
        export(args.seed, device=args.device)
    elif args.action == "fuse":
        fuse(args.seed, device=args.device)
    else:
        summarize()


if __name__ == "__main__":
    main()
