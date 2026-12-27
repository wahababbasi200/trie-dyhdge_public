r"""
paysim_gat_balances.py
----------------------
Exploratory treatment run (2026-11-07): does the GATv2 structural encoder on PaySim improve when its
edges carry the balance fields? Two pre-specified configurations, no selection between variants:

  control    the run of 2026-11-07, `python -m src.structural_encoder.training.train --dataset paysim`
             (edges: log amount, hour and weekday sin/cos, t_relative, type one-hot) -> test AP 0.129
  treatment  this script: the same model, config, split and seeds, plus five edge features carrying
             the balance information the PaySim BiLSTM receives (sequence_builder.py:136-154):
             log1p of oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, and of
             clip(amount / (oldbalanceOrg + 1), 0, 100). No hand-made "drained" flag is added.
             The BiLSTM's two signed deltas are left out: they are differences of fields given here.

The PaySim graph adapter in src/structural_encoder is not changed, so the control stays
reproducible; this script builds its own snapshots with the shared builder (statistics fitted on
train only) and calls the trainer's own train_gat / evaluate_gat. Checkpoints are chosen on
validation AP; test is only scored.

Outputs: results/structural_encoder/model_artifacts/paysim_balances/seed_*/results.json and
results/structural_encoder/results_summary_paysim_balances.json. Completed seeds are skipped.
Snapshot cache: data/processed/structural/paysim_balances/snapshots.pt (about 4 minutes to build).

Usage:
    .\.venv310\Scripts\python.exe scripts/paysim_gat_balances.py [--seeds 42 123]
"""
import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json, sha256  # noqa: E402
from src.structural_encoder.data.graph_builder import (  # noqa: E402
    PAYSIM_FILTERED, EdgeTable, build_all_snapshots)
from src.structural_encoder.models.gat_model import save_model  # noqa: E402
from src.structural_encoder.training.train import (  # noqa: E402
    ALL_SEEDS, EVAL_FANOUT, _aggregate_results, _load_config, evaluate_gat, train_gat)

logger = logging.getLogger("paysim_gat_balances")
NAME = "paysim_balances"
CACHE = ROOT / "data" / "processed" / "structural" / NAME / "snapshots.pt"
ARTIFACTS = ROOT / "results" / "structural_encoder" / "model_artifacts" / NAME
SUMMARY = ROOT / "results" / "structural_encoder" / f"results_summary_{NAME}.json"
BALANCES = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")


def load_edges() -> EdgeTable:
    """The PaySim adapter of graph_builder plus the balance fields as numeric edge columns."""
    df = pd.read_parquet(PAYSIM_FILTERED, columns=["step", "type", "amount", "nameOrig", "nameDest", *BALANCES])
    step = df["step"].astype(np.int64)
    frame = pd.DataFrame({
        "src": df["nameOrig"].astype(str),
        "dst": df["nameDest"].astype(str),
        "t": step,
        "amount": df["amount"].astype(np.float64),
        "hour": step % 24,
        "dow": (step // 24) % 7,
        "type": df["type"].astype(str),
        **{c: df[c].astype(np.float64) for c in BALANCES},
        "drain_ratio": np.clip(df["amount"] / (df["oldbalanceOrg"] + 1.0), 0, 100).astype(np.float64),
    })
    return EdgeTable(frame=frame, numeric_cols=("amount", *BALANCES, "drain_ratio"),
                     cyclical_cols={"hour": 24, "dow": 7}, categorical_cols=("type",))


def snapshots():
    if CACHE.exists():
        logger.info("Loading cached snapshots: %s", CACHE)
        # Our own pickled GraphSnapshot dataclasses, as train.py loads its cache.
        return torch.load(CACHE, map_location="cpu", weights_only=False)
    snaps = build_all_snapshots(load_edges(), dataset="paysim")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(snaps, CACHE)
    logger.info("Snapshots cached -> %s", CACHE)
    return snaps


def main(seeds):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
                        datefmt="%H:%M:%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _load_config()
    snaps = snapshots()
    logger.info("edge features (%d): %s", len(snaps["train"].edge_feature_names), snaps["train"].edge_feature_names)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    results = {}
    for seed in seeds:
        run = f"gat_{NAME}_seed{seed}"
        adir = ARTIFACTS / f"seed_{seed}"
        rfile = adir / "results.json"
        if rfile.exists():
            results[run] = json.loads(rfile.read_text())
            logger.info("SKIP   %s  test_pr_auc=%.4f", run, results[run]["test_pr_auc"])
            continue
        adir.mkdir(parents=True, exist_ok=True)
        logger.info("START  %s", run)
        model, history = train_gat(snaps, cfg, seed, device)
        save_model(model, str(adir / "gat_classifier.pt"))
        sampled = history["sampled"]
        val = evaluate_gat(model, snaps["val"], device, split_name="val", sampled=sampled, fanout=EVAL_FANOUT)
        test = evaluate_gat(model, snaps["test"], device, threshold=val["val_threshold"], split_name="test",
                            sampled=sampled, fanout=EVAL_FANOUT)
        metrics = {**val, **test, "best_epoch": history["best_epoch"], "best_val_pr_auc": history["best_val_pr_auc"],
                   "sampled": sampled, "fanout": history["fanout"], "eval_fanout": history["eval_fanout"],
                   "batch_size": history["batch_size"], "seed": seed, "variant": NAME,
                   "edge_features": snaps["train"].edge_feature_names, "git_head": head,
                   "script_sha256": sha256(Path(__file__)), "snapshots_sha256": sha256(CACHE)}
        atomic_json(rfile, metrics)
        results[run] = metrics
        logger.info("DONE   %s  val_pr_auc=%.4f  test_pr_auc=%.4f", run, metrics["val_pr_auc"], metrics["test_pr_auc"])
    summary = {**_aggregate_results(results), "per_seed": results, "variant": NAME}
    atomic_json(SUMMARY, summary)
    logger.info("summary -> %s", SUMMARY.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=ALL_SEEDS)
    main(parser.parse_args().seeds)
