"""
train.py
--------
Training pipeline for the GATv2 structural encoder.

Full-graph training on time-bounded snapshots (see data/graph_builder.py):
each epoch is one forward pass over the split's snapshot with the loss taken
on the labeled (receiver, in-split) nodes only. Validation scores come from
the val snapshot (edges <= val boundary), test scores from the full snapshot —
the same information-availability semantics as the temporal split everywhere
else in this project.

Protocol identical to the other encoders: weighted BCE with
pos_weight = n_neg/n_pos, Adam, early stopping on validation PR-AUC,
threshold chosen on the val PR curve, PR-AUC primary, seeds
{42, 123, 456, 256, 789}, per-seed results.json + aggregate summary.

Usage:
    python -m src.structural_encoder.training.train --dataset paysim --seeds 42
    python -m src.structural_encoder.training.train --dataset paysim --no-mlflow
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.structural_encoder.data.graph_builder import (
    DATASET_ADAPTERS,
    GraphSnapshot,
    build_all_snapshots,
)
from src.structural_encoder.data.loaders import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FANOUT,
    EVAL_FANOUT,
    attention_bytes,
    make_loader,
    predict_in_batches,
    seed_slice,
    should_sample,
)
from src.structural_encoder.models.gat_model import GATClassifier, save_model
from src.semantic_encoder.training.evaluate import (
    compute_metrics,
    find_optimal_threshold,
    format_results_table,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
from src import datasets as dataset_registry

logger = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "results" / "structural_encoder"
ARTIFACTS_PATH = RESULTS_DIR / "model_artifacts"
CACHE_ROOT = PROJECT_ROOT / "data" / "processed" / "structural"

ALL_SEEDS = [42, 123, 456, 256, 789]

# paysim: canonical split cut on last_step; ibm_aml: window-instance design
# (docs/IBM_AML_EDA_2026-09-19.md). Both resolve their boundaries through
# graph_builder.split_boundaries.
DATASET_LOADERS = DATASET_ADAPTERS


def _load_config() -> dict:
    config_path = PROJECT_ROOT / "configs" / "experiment_config.yaml"
    if config_path.exists():
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


# ── Snapshots (built once, cached) ───────────────────────────────────────────

def prepare_snapshots(dataset: str, cache_dir: Optional[Path] = None,
                      use_cache: bool = True) -> Dict[str, GraphSnapshot]:
    """Build (or load) the three scaled snapshots for a dataset."""
    if dataset not in DATASET_LOADERS:
        raise NotImplementedError(
            f"No graph adapter for dataset '{dataset}'. Available: "
            f"{sorted(DATASET_LOADERS)}.")
    cache_dir = Path(cache_dir) if cache_dir else CACHE_ROOT / dataset
    cache_file = cache_dir / "snapshots.pt"
    if use_cache and cache_file.exists():
        logger.info("Loading cached snapshots: %s", cache_file)
        return torch.load(cache_file, map_location="cpu", weights_only=False)

    table = DATASET_LOADERS[dataset]()
    snapshots = build_all_snapshots(table, dataset=dataset)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(snapshots, cache_file)
        logger.info("Snapshots cached -> %s", cache_file)
    return snapshots


# ── Training ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def _predict(model: GATClassifier, snap: GraphSnapshot, device: torch.device,
             sampled: bool = False, fanout=None,
             batch_size: int = 4096) -> np.ndarray:
    """Sigmoid probabilities for the snapshot's labeled nodes, in canonical order."""
    if sampled:
        return predict_in_batches(model, snap, device, batch_size=batch_size,
                                  fanout=fanout)
    model.eval()
    logits = model(snap.x.to(device), snap.edge_index.to(device),
                   snap.edge_attr.to(device))
    return torch.sigmoid(logits[snap.labeled_index.to(device)]).cpu().numpy()


def train_gat(
    snapshots: Dict[str, GraphSnapshot],
    cfg: dict,
    seed: int,
    device: torch.device,
    sampled: Optional[bool] = None,
) -> tuple:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    gat_cfg = cfg.get("models", {}).get("gat", {})
    mlp_cfg = cfg.get("models", {}).get("downstream_mlp", {})
    train_cfg = cfg.get("models", {}).get("training", {})

    train_snap, val_snap = snapshots["train"], snapshots["val"]
    model = GATClassifier(
        node_dim=train_snap.x.shape[1],
        edge_dim=train_snap.edge_attr.shape[1],
        hidden_size=gat_cfg.get("hidden_size", 128),
        heads=gat_cfg.get("heads", 4),
        output_dim=gat_cfg.get("output_dim", 128),
        gat_dropout=gat_cfg.get("dropout", 0.2),
        mlp_hidden_dims=tuple(mlp_cfg.get("hidden_dims", [256, 128])),
        mlp_dropout=mlp_cfg.get("dropout", 0.3),
    ).to(device)
    total = sum(p.numel() for p in model.parameters())
    logger.info("Model params: %d", total)

    y_train = train_snap.y
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32).to(device)
    logger.info("pos_weight=%.2f (n_pos=%d, n_neg=%d)", pos_weight.item(), n_pos, n_neg)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=gat_cfg.get("lr", 1e-3))
    patience = train_cfg.get("early_stopping_patience", 5)

    # Sampling decision. Full-graph attention on IBM-AML needs ~6.8 GiB (train)
    # and ~9.7 GiB (test) for a single intermediate tensor, so anything past the
    # edge limit is trained with bounded neighbourhoods instead.
    fanout = list(gat_cfg.get("fanout", DEFAULT_FANOUT))
    batch_size = int(gat_cfg.get("batch_size", DEFAULT_BATCH_SIZE))
    if sampled is None:
        sampled = should_sample(train_snap)
    gib = attention_bytes(train_snap, model.hparams["heads"],
                          model.hparams["hidden_size"]) / 1024 ** 3
    logger.info("Training mode: %s (full-graph attention would need ~%.2f GiB "
                "per intermediate)", "neighbour-sampled" if sampled else "full-graph", gib)
    # Sampled runs take many optimiser steps per epoch; full-graph runs take one,
    # so they need far more epochs to converge.
    max_epochs = int(gat_cfg.get("max_epochs_sampled", 30) if sampled
                     else gat_cfg.get("max_epochs", 200))

    best_pr_auc, best_state, best_epoch, no_improve = -1.0, None, 0, 0
    train_losses, val_pr_aucs = [], []

    if sampled:
        loader = make_loader(train_snap, batch_size=batch_size, fanout=fanout,
                             shuffle=True)
        logger.info("Sampled loader: fan-out %s, batch %d, %d batches/epoch",
                    fanout, batch_size, len(loader))
    else:
        x = train_snap.x.to(device)
        edge_index = train_snap.edge_index.to(device)
        edge_attr = train_snap.edge_attr.to(device)
        labeled = train_snap.labeled_index.to(device)
        y = y_train.to(device)

    for epoch in range(1, max_epochs + 1):
        model.train()
        if sampled:
            epoch_loss, seen = 0.0, 0
            for batch in loader:
                batch = batch.to(device)
                seeds = seed_slice(batch)
                optimizer.zero_grad()
                logits = model(batch.x, batch.edge_index, batch.edge_attr)
                loss = criterion(logits[seeds], batch.y[seeds])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * batch.batch_size
                seen += batch.batch_size
            loss_value = epoch_loss / max(seen, 1)
        else:
            optimizer.zero_grad()
            logits = model(x, edge_index, edge_attr)
            loss = criterion(logits[labeled], y)
            loss.backward()
            optimizer.step()
            loss_value = float(loss.item())
        train_losses.append(loss_value)

        # Exhaustive neighbourhoods at evaluation: sampling noise here would
        # make early stopping select on a coin flip.
        val_scores = _predict(model, val_snap, device, sampled=sampled,
                              fanout=EVAL_FANOUT)
        val_pr_auc = float(average_precision_score(val_snap.y.numpy(), val_scores))
        val_pr_aucs.append(val_pr_auc)
        logger.info("Epoch %3d/%d  loss=%.4f  val_pr_auc=%.4f",
                    epoch, max_epochs, loss_value, val_pr_auc)

        if val_pr_auc > best_pr_auc:
            best_pr_auc, best_epoch, no_improve = val_pr_auc, epoch, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping at epoch %d (best=%.4f at %d)",
                            epoch, best_pr_auc, best_epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history = {"train_loss": train_losses, "val_pr_auc": val_pr_aucs,
               "best_epoch": best_epoch, "best_val_pr_auc": best_pr_auc,
               # recorded so sampled and full-graph runs stay distinguishable
               "sampled": bool(sampled),
               "fanout": fanout if sampled else None,
               "eval_fanout": EVAL_FANOUT if sampled else None,
               "batch_size": batch_size if sampled else None,
               "max_epochs": max_epochs}
    return model, history


def evaluate_gat(model: GATClassifier, snap: GraphSnapshot, device: torch.device,
                 threshold: Optional[float] = None, split_name: str = "eval",
                 sampled: bool = False, fanout=None) -> Dict[str, float]:
    y_score = _predict(model, snap, device, sampled=sampled, fanout=fanout)
    metrics = compute_metrics(snap.y.numpy().astype(int), y_score, threshold=threshold)
    logger.info("[%s] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  thr=%.4f",
                split_name, metrics["pr_auc"], metrics["roc_auc"],
                metrics["f1"], metrics["threshold"])
    return {f"{split_name}_{k}": v for k, v in metrics.items()}


# ── Per-seed experiment ──────────────────────────────────────────────────────

def run_experiment(
    seed: int,
    snapshots: Dict[str, GraphSnapshot],
    cfg: dict,
    device: torch.device,
    dataset: str,
    sampled: Optional[bool] = None,
) -> Dict:
    run_name = f"gat_{dataset}_seed{seed}"
    # Non-PaySim artifacts live under the dataset's own results root, matching
    # the semantic and temporal trainers. They used to land in
    # results/structural_encoder/model_artifacts/<dataset>/, which sat OUTSIDE
    # the results/<dataset> backup scope -- so GAT checkpoints were silently
    # excluded from every backup.
    artifacts = (ARTIFACTS_PATH / dataset if dataset == "paysim"
                 else dataset_registry.get(dataset).results_root / "structural_encoder"
                 / "model_artifacts")
    adir = artifacts / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"
    from src.provenance import prepare_run, atomic_json, training_artifacts
    provenance = prepare_run(adir, dataset, {"seed": seed, "config": cfg, "sampled": sampled})
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, dataset, run_name)
        logger.info("SKIP   %s  (results.json exists)  test_pr_auc=%.4f",
                    run_name, metrics.get("test_pr_auc", float("nan")))
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    model, history = train_gat(snapshots, cfg, seed, device, sampled=sampled)
    save_model(model, str(adir / "gat_classifier.pt"))

    was_sampled, fanout = history["sampled"], history["fanout"]
    val_metrics = evaluate_gat(model, snapshots["val"], device, split_name="val",
                               sampled=was_sampled, fanout=EVAL_FANOUT)
    test_metrics = evaluate_gat(model, snapshots["test"], device,
                                threshold=val_metrics["val_threshold"],
                                split_name="test",
                                sampled=was_sampled, fanout=EVAL_FANOUT)

    all_metrics = {**val_metrics, **test_metrics,
                   "best_epoch": history["best_epoch"],
                   "best_val_pr_auc": history["best_val_pr_auc"],
                   "sampled": was_sampled, "fanout": fanout,
                   "eval_fanout": EVAL_FANOUT if was_sampled else None,
                   "batch_size": history["batch_size"],
                   "dataset": dataset, "seed": seed}
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)
    logger.info("DONE   %s  val_pr_auc=%.4f  test_pr_auc=%.4f", run_name,
                all_metrics["val_pr_auc"], all_metrics["test_pr_auc"])
    return all_metrics


def _aggregate_results(all_results: Dict[str, Dict]) -> Dict:
    metrics_to_agg = ["test_pr_auc", "test_roc_auc", "test_f1",
                      "test_precision", "test_recall", "val_pr_auc"]
    summary = {}
    for metric in metrics_to_agg:
        values = [m[metric] for m in all_results.values() if metric in m]
        if values:
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values))
    return summary


def main(dataset: str = "paysim", seeds: Optional[List[int]] = None,
         use_cache: bool = True, sampled: Optional[bool] = None) -> None:
    seeds = seeds or ALL_SEEDS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    cfg = _load_config()
    snapshots = prepare_snapshots(dataset, use_cache=use_cache)

    all_results: Dict[str, Dict] = {}
    failed: List[str] = []
    for seed in seeds:
        run_name = f"gat_{dataset}_seed{seed}"
        try:
            all_results[run_name] = run_experiment(seed, snapshots, cfg, device,
                                                   dataset, sampled=sampled)
        except Exception as exc:
            logger.error("FAILED %s: %s", run_name, exc, exc_info=True)
            failed.append(run_name)

    logger.info("\n%s\n%s\n%s", "=" * 70, format_results_table(all_results), "=" * 70)
    summary = _aggregate_results(all_results)
    summary["per_seed"] = all_results
    summary["dataset"] = dataset
    results_dir = (RESULTS_DIR if dataset == "paysim"
                   else dataset_registry.get(dataset).results_root / "structural_encoder")
    summary_path = results_dir / f"results_summary_{dataset}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Results summary saved to %s", summary_path)

    if failed:
        raise RuntimeError(f"Training failed for: {', '.join(failed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GATv2 structural encoder")
    parser.add_argument("--dataset", default="paysim", choices=sorted(DATASET_LOADERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--sampling", choices=["auto", "sampled", "full"],
                        default="auto",
                        help="auto samples when the graph exceeds the edge limit; "
                             "'full' forces full-graph attention and will OOM on "
                             "IBM-AML-sized graphs")
    parser.add_argument("--no-cache", action="store_true",
                        help="Rebuild snapshots instead of loading the cache")
    args = parser.parse_args()
    main(dataset=args.dataset, seeds=args.seeds, use_cache=not args.no_cache,
         sampled={"auto": None, "sampled": True, "full": False}[args.sampling])
