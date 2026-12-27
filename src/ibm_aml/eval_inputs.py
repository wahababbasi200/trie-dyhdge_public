"""
eval_inputs.py
--------------
Build TEST inputs for an alternative evaluation window, for inference-only
re-evaluation of the completed clean_v1 models.

Why: the canonical test window (minute 11716 to 25458) ends inside the
simulator's laundering tail. Background activity in HI-Small stops at minute
14399 (2022-09-10 23:59), yet laundering continues: 655 of the 1,108 later
transactions are illicit. Every snapshot-relative feature (graph recency,
graph `t_relative`) is then measured from a boundary 7.7 days after normal
activity stopped. See docs/CODEX_REVIEW_ASSESSMENT_2026-10-18.md.

What changes and what does not:
    * only the TEST inputs are rebuilt, for accounts receiving in
      (11716, window_end]; train and validation inputs are untouched, so every
      existing checkpoint is evaluated without retraining;
    * every train-fitted transform is REUSED, never refitted: FX rates,
      tokenizer thresholds, segmentation thresholds, the sequence scaler and
      the absolute-time normaliser it was fitted with (canonical test end),
      graph categories and graph feature statistics.

Safety: the same code first rebuilds the CANONICAL test inputs and must
reproduce data/processed/** exactly (tables, tokens, sequences and the scaled
graph snapshot). Nothing is written otherwise, so the corrected window can
differ from the canonical one only through its window end.

Outputs (immutable; a different window needs a new name):
    data/processed/ibm_aml/eval_windows/<window>/
        test_accounts.parquet       canonical schema, window_end = window end
        labels.parquet              receiver label, sent-laundering flag, involvement
        full_window_labels.parquet  the same labels for the canonical test window
        test_tokenized.parquet      semantic view input
        test_sequences.npz, test_account_ids.json   temporal view input (scaled)
        test_snapshot.pt            structural view input (scaled GraphSnapshot)
        build_manifest.json         checksums, sources, reference checks

Usage:
    python -m src.ibm_aml.eval_inputs --window pretail_v1
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import logging
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.provenance import json_hash, sha256

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROCESSED = PROJECT_ROOT / "data" / "processed"
CANONICAL = {
    "split_config": PROCESSED / "ibm_aml" / "split_config.json",
    "test_accounts": PROCESSED / "ibm_aml" / "test_accounts.parquet",
    "tokenizer_config": PROCESSED / "ibm_aml_semantic" / "tokenizer_config.json",
    "segmentation_config": PROCESSED / "ibm_aml_semantic" / "segmentation_config.json",
    "fx_rates": PROCESSED / "ibm_aml_semantic" / "fx_rates.json",
    "test_tokenized": PROCESSED / "ibm_aml_semantic" / "test_tokenized.parquet",
    "scaler": PROCESSED / "ibm_aml_temporal" / "scaler.npz",
    "test_sequences": PROCESSED / "ibm_aml_temporal" / "test_sequences.npz",
    "test_account_ids": PROCESSED / "ibm_aml_temporal" / "test_account_ids.json",
    "snapshots": PROCESSED / "structural" / "ibm_aml" / "snapshots.pt",
}
RAW_TRANS = PROJECT_ROOT / "data" / "ibm_aml" / "HI-Small_Trans.csv"
# Under a directory sync_hf already manages: a new top-level state directory
# would make every older pinned notebook reject the merged remote manifest.
OUTPUT_ROOT = PROCESSED / "ibm_aml" / "eval_windows"

# Registered windows. `end` is inclusive, in minutes since 2022-09-01 00:00.
WINDOWS: Dict[str, Dict] = {
    "pretail_v1": {
        "end": 14399,
        "description": ("Canonical test window cut at 2022-09-10 23:59 (minute 14399), "
                        "the last minute of background activity in HI-Small. Later "
                        "transactions (1,108, 59.1% laundering) are excluded."),
    },
}
OUTPUT_FILES = ("test_accounts.parquet", "labels.parquet", "full_window_labels.parquet",
                "test_tokenized.parquet", "test_sequences.npz", "test_account_ids.json",
                "test_snapshot.pt")
SOURCE_MODULES = ("src/ibm_aml/eval_inputs.py", "src/ibm_aml/preprocessing.py",
                  "src/ibm_aml/fx.py", "src/ibm_aml/tokenizer.py", "src/ibm_aml/segmentation.py",
                  "src/ibm_aml/sequences.py", "src/structural_encoder/data/graph_builder.py")


# ── Pure building blocks (also used by the tests) ────────────────────────────

def window_table(df: pd.DataFrame, bounds: Dict[str, int], end: int) -> pd.DataFrame:
    """Test-window instances for a window ending at `end`, canonical schema."""
    from src.ibm_aml.preprocessing import build_split_table

    if not bounds["val"] < end <= bounds["test"]:
        raise ValueError(f"Window end {end} must lie in ({bounds['val']}, {bounds['test']}]")
    cut = df[df["t"] <= end]
    return build_split_table(cut, "test", {**bounds, "test": end})


def label_table(df: pd.DataFrame, table: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Receiver label plus the secondary involvement label for one window.

    `sent_laundering` marks instances that sent at least one laundering
    transaction inside the window. They are labelled negative by the receiver
    rule; `is_involved` counts them as positive. Evaluation only: the trained
    models were fitted on the receiver label.
    """
    window = df[(df["t"] > start) & (df["t"] <= end)]
    senders = pd.Index(pd.unique(window.loc[window["is_laundering"] == 1, "src"]))
    receiver = table["is_fraud_receiver"].astype(np.int8)
    sent = table.index.isin(senders).astype(np.int8)
    labels = pd.DataFrame({
        "is_fraud_receiver": receiver.to_numpy(),
        "sent_laundering": sent,
        "is_involved": np.maximum(receiver.to_numpy(), sent).astype(np.int8),
        "last_t": table["last_t"].to_numpy(np.int64),
    }, index=table.index)
    labels.index.name = "account_id"
    return labels


TOKEN_COLUMNS = ("tok_fmt", "tok_amt", "tok_time", "tok_day", "tok_freq", "tok_cur", "tok_bank")


def compact_tokens(tokenized: pd.DataFrame) -> pd.DataFrame:
    """Store token columns as categoricals: about 2 GiB less for 5.08M rows.

    `build_sequences` reads them back with `to_numpy(dtype=object)`, which
    yields the same strings, so the sequences it assembles are unchanged.
    """
    for column in TOKEN_COLUMNS:
        tokenized[column] = tokenized[column].astype("category")
    return tokenized


def token_frame(tokenized: pd.DataFrame, table: pd.DataFrame, seg_config: Dict,
                end: int) -> pd.DataFrame:
    """Semantic input in the exact layout notebook 10 writes."""
    from src.ibm_aml import segmentation as segm
    from src.ibm_aml import tokenizer as tok

    ids = table.index.to_numpy().astype(str)
    segments = segm.assign(table, seg_config).to_dict()
    built = tok.build_sequences(tokenized, ids, segments, end)
    return pd.DataFrame({
        "account_id": list(built.keys()),
        "tokens": [" ".join(s) for s in built.values()],
        "n_tokens": np.array([len(s) for s in built.values()]),
        "is_fraud_receiver": table.loc[list(built.keys()), "is_fraud_receiver"].to_numpy(),
    })


def sequence_data(df: pd.DataFrame, features: pd.DataFrame, table: pd.DataFrame,
                  scaler, end: int):
    """Temporal input, scaled with the saved TRAIN scaler."""
    from src.ibm_aml import sequences as seq

    sd = seq.build_split_sequences(df, features, table.index.to_numpy().astype(str),
                                   table["is_fraud_receiver"].to_dict(), end)
    sd.sequences = scaler.transform(sd.sequences, sd.lengths)
    return sd


def graph_snapshot(edge_table, categories, spec, table: pd.DataFrame, end: int):
    """Structural input: a test snapshot scaled with TRAIN feature statistics."""
    from src.structural_encoder.data.graph_builder import build_snapshot

    snap = build_snapshot(edge_table, "test", end, table, categories)
    return spec.apply(snap)


# ── Reference comparisons ────────────────────────────────────────────────────

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Reference reproduction failed: {message}. Nothing was written.")


def compare_sequences(rebuilt, path: Path, ids_path: Path) -> None:
    with np.load(path) as canonical:
        _require(np.array_equal(rebuilt.sequences, canonical["sequences"]), "temporal sequences")
        _require(np.array_equal(rebuilt.lengths, canonical["lengths"]), "temporal lengths")
        _require(np.array_equal(rebuilt.labels, canonical["labels"]), "temporal labels")
    _require(list(rebuilt.account_ids) == json.loads(ids_path.read_text()), "temporal account ids")


def compare_snapshot(rebuilt, canonical) -> None:
    for name in ("x", "edge_index", "edge_attr", "labeled_index", "y"):
        _require(torch.equal(getattr(rebuilt, name), getattr(canonical, name)), f"snapshot {name}")
    _require(np.array_equal(rebuilt.node_ids, canonical.node_ids), "snapshot node ids")
    _require(np.array_equal(rebuilt.labeled_account_ids, canonical.labeled_account_ids),
             "snapshot labelled ids")
    _require(list(rebuilt.edge_feature_names) == list(canonical.edge_feature_names),
             "snapshot edge feature names")
    _require(int(rebuilt.boundary) == int(canonical.boundary), "snapshot boundary")


# ── Build ────────────────────────────────────────────────────────────────────

def _versions() -> Dict[str, str]:
    import pyarrow
    import scipy
    import sklearn
    import torch_geometric
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "torch": torch.__version__, "torch_geometric": torch_geometric.__version__}


def build(window: str, output_root: Path = OUTPUT_ROOT) -> Path:
    from src.ibm_aml import preprocessing
    from src.ibm_aml.sequences import PerFeatureScaler, transaction_features
    from src.ibm_aml.tokenizer import tokenize_transactions
    from src.structural_encoder.data.graph_builder import (
        FeatureSpec, build_snapshot, fit_categories, load_canonical_split,
        load_ibm_aml_edges)

    if window not in WINDOWS:
        raise KeyError(f"Unknown window {window!r}; registered: {sorted(WINDOWS)}")
    end = int(WINDOWS[window]["end"])
    destination = Path(output_root) / window
    if destination.exists():
        raise FileExistsError(f"{destination} exists. Windows are immutable; register a new name.")

    config = json.loads(CANONICAL["split_config"].read_text())
    bounds = {k: int(v) for k, v in config["window_ends_t"].items()}
    raw_hash = sha256(RAW_TRANS)
    _require(raw_hash == config["source_files"][RAW_TRANS.name]["sha256"],
             "raw CSV differs from the one the canonical split was built from")
    sources = {name: sha256(path) for name, path in CANONICAL.items()}
    sources[RAW_TRANS.name] = raw_hash

    logger.info("Loading transactions and converting amounts with train-fitted rates")
    df = preprocessing.load_transactions()
    df, rates = preprocessing.add_reference_amounts(df, bounds["train"])
    # Memory only: the raw account columns are already folded into src/dst and
    # nothing downstream reads them. The reference checks below prove that
    # outputs are unchanged.
    df = df.drop(columns=["from_acct", "to_acct", "amt_recv"])
    gc.collect()
    _require(rates == config["fx_rates"], "FX rates (split_config)")
    _require(rates == json.loads(CANONICAL["fx_rates"].read_text())["rates"],
             "FX rates (fx_rates.json)")

    # Tables and labels.
    canonical_table = pd.read_parquet(CANONICAL["test_accounts"])
    full_table = window_table(df, bounds, bounds["test"])
    pd.testing.assert_frame_equal(full_table, canonical_table)
    table = window_table(df, bounds, end)
    labels = label_table(df, table, bounds["val"], end)
    full_labels = label_table(df, full_table, bounds["val"], bounds["test"])
    full_labels["tail_active"] = (full_labels["last_t"] > end).astype(np.int8)
    logger.info("Window %s: %d instances, %d receiver positives, %d involved (canonical: %d / %d)",
                window, len(table), int(labels.is_fraud_receiver.sum()),
                int(labels.is_involved.sum()), len(full_table),
                int(full_labels.is_fraud_receiver.sum()))

    # Semantic view.
    tok_config = json.loads(CANONICAL["tokenizer_config"].read_text())
    seg_config = json.loads(CANONICAL["segmentation_config"].read_text())
    logger.info("Tokenising %d transactions with the saved train thresholds", len(df))
    tokenized = compact_tokens(tokenize_transactions(df, tok_config))
    gc.collect()
    reference_tokens = token_frame(tokenized, full_table, seg_config, bounds["test"])
    pd.testing.assert_frame_equal(reference_tokens, pd.read_parquet(CANONICAL["test_tokenized"]))
    tokens = token_frame(tokenized, table, seg_config, end)
    del tokenized, reference_tokens
    gc.collect()
    logger.info("Semantic reference reproduced exactly")

    # Temporal view. The absolute-time feature keeps its canonical normaliser
    # (the canonical test end): the saved scaler was fitted on that scale.
    scaler = PerFeatureScaler.load(CANONICAL["scaler"])
    features = transaction_features(df, bounds["test"])
    compare_sequences(sequence_data(df, features, full_table, scaler, bounds["test"]),
                      CANONICAL["test_sequences"], CANONICAL["test_account_ids"])
    sequences = sequence_data(df, features, table, scaler, end)
    del features, df
    gc.collect()
    logger.info("Temporal reference reproduced exactly")

    # Structural view: refit the train-only feature statistics exactly as the
    # canonical build did, then compare the scaled canonical test snapshot.
    edges = load_ibm_aml_edges(rates=rates)
    categories = fit_categories(edges, bounds["train"])
    train_snapshot = build_snapshot(edges, "train", bounds["train"],
                                    load_canonical_split("ibm_aml")["train"], categories)
    spec = FeatureSpec.fit(train_snapshot, categories)
    del train_snapshot
    gc.collect()
    reference_snapshot = graph_snapshot(edges, categories, spec, full_table, bounds["test"])
    canonical_snapshots = torch.load(CANONICAL["snapshots"], map_location="cpu", weights_only=False)
    compare_snapshot(reference_snapshot, canonical_snapshots["test"])
    del reference_snapshot, canonical_snapshots
    gc.collect()
    snapshot = graph_snapshot(edges, categories, spec, table, end)
    del edges
    gc.collect()
    logger.info("Structural reference reproduced exactly")

    # Cross-view agreement on the new window.
    ids = table.index.to_numpy().astype(str)
    _require(list(tokens["account_id"]) == list(ids), "token rows vs window table")
    _require(list(sequences.account_ids) == list(ids), "sequence rows vs window table")
    _require(np.array_equal(snapshot.labeled_account_ids.astype(str), ids), "graph rows vs window table")
    y = table["is_fraud_receiver"].to_numpy()
    _require(np.array_equal(tokens["is_fraud_receiver"].to_numpy(), y), "token labels")
    _require(np.array_equal(sequences.labels, y.astype(np.float32)), "sequence labels")
    _require(np.array_equal(snapshot.y.numpy(), y.astype(np.float32)), "graph labels")
    _require(int(snapshot.boundary) == end, "graph boundary")

    # Write into a staging directory, then publish atomically.
    staging = destination.with_name(f".{window}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        table.to_parquet(staging / "test_accounts.parquet")
        labels.to_parquet(staging / "labels.parquet")
        full_labels.to_parquet(staging / "full_window_labels.parquet")
        tokens.to_parquet(staging / "test_tokenized.parquet", index=False)
        np.savez_compressed(staging / "test_sequences.npz", sequences=sequences.sequences,
                            lengths=sequences.lengths, labels=sequences.labels)
        (staging / "test_account_ids.json").write_text(json.dumps(sequences.account_ids))
        torch.save(snapshot, staging / "test_snapshot.pt")
        manifest = {
            "schema": 1, "dataset": "ibm_aml", "window": window,
            "definition": WINDOWS[window]["description"],
            "window_start_exclusive": bounds["val"], "window_end_inclusive": end,
            "canonical_bounds": bounds,
            "counts": {
                "instances": int(len(table)),
                "receiver_positives": int(labels.is_fraud_receiver.sum()),
                "sent_laundering_negatives": int(((labels.sent_laundering == 1)
                                                   & (labels.is_fraud_receiver == 0)).sum()),
                "involved_positives": int(labels.is_involved.sum()),
                "canonical_instances": int(len(full_table)),
                "canonical_receiver_positives": int(full_labels.is_fraud_receiver.sum()),
                "canonical_involved_positives": int(full_labels.is_involved.sum()),
                "canonical_tail_active": int(full_labels.tail_active.sum()),
                "canonical_tail_active_positives": int(
                    ((full_labels.tail_active == 1) & (full_labels.is_fraud_receiver == 1)).sum()),
                "graph_nodes": int(snapshot.num_nodes),
                "graph_edges": int(snapshot.edge_index.shape[1]),
            },
            "reused_transforms": ["fx_rates (train)", "tokenizer thresholds (train)",
                                  "segmentation thresholds (train)",
                                  "sequence scaler (train) and time_in_window normaliser "
                                  f"t/{bounds['test']}",
                                  "graph categories and feature statistics (train snapshot)"],
            "reference_reproduction": {
                "canonical_test_table": "identical", "canonical_test_tokens": "identical",
                "canonical_test_sequences": "identical",
                "canonical_test_snapshot": "identical (x, edge_index, edge_attr, labels, ids)"},
            "sources": sources,
            "code": {rel: sha256(PROJECT_ROOT / rel) for rel in SOURCE_MODULES},
            "versions": _versions(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": {name: {"sha256": sha256(staging / name),
                             "size": (staging / name).stat().st_size} for name in OUTPUT_FILES},
        }
        (staging / "build_manifest.json").write_text(json.dumps(manifest, indent=2))
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    logger.info("Wrote %s (manifest hash %s)", destination, json_hash(manifest)[:16])
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", default="pretail_v1", choices=sorted(WINDOWS))
    args = parser.parse_args()
    build(args.window)


if __name__ == "__main__":
    main()
