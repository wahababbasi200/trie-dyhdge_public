"""
baselines.py
------------
Tree and linear baselines for the B4E three-view study (docs/ETH_PHISH_THREE_VIEW.md).

    xgb_full   XGBoost on full-history account aggregates plus counterparty degree.
               Its configuration is chosen from a 12-point grid by mean validation AP over
               two seeds; nothing is chosen on test.
    xgb_w30    the same configuration on aggregates of the last 30 events only, the
               events the BiLSTM and BERT read (matched information)
    rf         random forest on the full aggregates, fixed settings
    lr         logistic regression on standardised full aggregates, fixed settings

Five seeds each. Scores for validation and test go to
results/eth_phish/three_view_v1/baselines/<model>/seed_<s>/predictions.npz, in float64 so the
saved scores reproduce the recorded metrics exactly (float32 created ties that moved LR's AP).

Run in a process that has not imported torch: torch loads its own OpenMP runtime, and XGBoost's
results then change even at a fixed thread count (measured 2026-11-04 on these aggregates).

Commands:
    grid       the XGBoost configuration search (validation only)
    run        all four baselines for every seed
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish import metrics as M  # noqa: E402
from src.provenance import atomic_json, json_hash, sha256  # noqa: E402

INPUTS = ROOT / "data" / "processed" / "eth_phish" / "v1"
SCOPE = ROOT / "results" / "eth_phish" / "three_view_v2"     # amendment 1: one scope for every model
OUT = SCOPE / "baselines"
SEEDS = (42, 123, 456, 256, 789)
GRID_SEEDS = (42, 123)
GRID = {"max_depth": (4, 6, 8), "learning_rate": (0.05, 0.1), "min_child_weight": (1, 5)}
XGB_FIXED = dict(n_estimators=1000, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                 eval_metric="aucpr", early_stopping_rounds=50, n_jobs=-1)
RF = dict(n_estimators=500, min_samples_leaf=5, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1)
LR = dict(C=1.0, class_weight="balanced", max_iter=3000)


def require_torch_free(allow=False):
    """XGBoost is deterministic within a process, but importing torch first changes its results."""
    if "torch" in sys.modules and not allow:
        raise RuntimeError("Run the baselines in a process without torch: importing torch changes "
                           "XGBoost's results (python -m src.eth_phish.baselines run)")


def environment():
    import os
    import sklearn
    import xgboost
    return {"xgboost": xgboost.__version__, "scikit_learn": sklearn.__version__, "cpu_count": os.cpu_count(),
            "torch_loaded": "torch" in sys.modules}


def load():
    record = json.loads((INPUTS / "inputs.json").read_text(encoding="utf-8"))
    if sha256(INPUTS / "aggregates.parquet") != record["files"]["aggregates.parquet"]:
        raise RuntimeError("aggregates.parquet changed since the inputs were built")
    agg = pd.read_parquet(INPUTS / "aggregates.parquet")
    feats = [c for c in agg.columns if c not in ("account_id", "split", "label")]
    full = [c for c in feats if not c.startswith("w30_")]
    w30 = [c for c in feats if c.startswith("w30_")]
    parts = {s: agg[agg["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return parts, full, w30, record


def xgb(params, seed):
    from xgboost import XGBClassifier
    return XGBClassifier(**XGB_FIXED, **params, random_state=seed)


def fit_xgb(parts, cols, params, seed, score=("val", "test")):
    """Early stopping on validation AP (aucpr); the test split is only scored, never used to choose."""
    model = xgb(params, seed)
    model.fit(parts["train"][cols], parts["train"]["label"],
              eval_set=[(parts["val"][cols], parts["val"]["label"])], verbose=False)
    return model, {s: model.predict_proba(parts[s][cols])[:, 1] for s in score}


def grid(parts=None, full=None, allow_torch=False):
    require_torch_free(allow_torch)
    if parts is None:
        parts, full, _, _ = load()
    rows = []
    keys = list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        params = dict(zip(keys, values))
        aps = []
        for seed in GRID_SEEDS:
            model, scores = fit_xgb(parts, full, params, seed, score=("val",))
            aps.append(M.average_precision(parts["val"]["label"], scores["val"]))
        rows.append({**params, "val_ap_mean": float(np.mean(aps)), "val_aps": aps})
        print(f"  {params}: val AP {np.mean(aps):.4f}", flush=True)
    best = max(rows, key=lambda r: r["val_ap_mean"])
    chosen = {k: best[k] for k in keys}
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "xgb_grid.json", {"grid": rows, "chosen": chosen, "rule": "max mean validation AP over seeds "
                                        f"{list(GRID_SEEDS)}; test never scored"})
    print(f"chosen {chosen}")
    return chosen


def run(allow_torch=False):
    require_torch_free(allow_torch)
    parts, full, w30, record = load()
    grid_file = OUT / "xgb_grid.json"
    chosen = (json.loads(grid_file.read_text(encoding="utf-8"))["chosen"] if grid_file.exists()
              else grid(parts, full, allow_torch))
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    def signed_log(x):
        return np.sign(x) * np.log1p(np.abs(x))

    config = {"xgb": {**XGB_FIXED, **chosen}, "rf": RF, "lr": LR, "full_columns": full, "w30_columns": w30,
              "inputs": record["files"]["aggregates.parquet"]}
    atomic_json(OUT / "config.json", {**config, "config_hash": json_hash(config), "environment": environment()})
    for name, cols in (("xgb_full", full), ("xgb_w30", w30), ("rf", full), ("lr", full)):
        for seed in SEEDS:
            target = OUT / name / f"seed_{seed}" / "predictions.npz"
            if target.exists():
                continue
            start = time.time()
            if name.startswith("xgb"):
                model, scores = fit_xgb(parts, cols, chosen, seed)
                extra = {"best_iteration": int(model.best_iteration)}
            else:
                model = (RandomForestClassifier(**RF, random_state=seed) if name == "rf" else
                         make_pipeline(FunctionTransformer(signed_log), StandardScaler(),
                                       LogisticRegression(**LR, random_state=seed)))
                model.fit(parts["train"][cols], parts["train"]["label"])
                scores = {s: model.predict_proba(parts[s][cols])[:, 1] for s in ("val", "test")}
                extra = {}
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **{f"{s}_scores": np.asarray(scores[s], dtype=np.float64) for s in scores},
                                **{f"{s}_account_ids": parts[s]["account_id"].to_numpy() for s in scores},
                                **{f"{s}_labels": parts[s]["label"].to_numpy() for s in scores})
            result = {s: M.alert_metrics(parts[s]["label"].to_numpy(), scores[s]) for s in scores}
            atomic_json(target.parent / "metrics.json", {**result, **extra, "seconds": round(time.time() - start, 1)})
            print(f"{name} seed {seed}: val AP {result['val']['ap']:.4f} ({time.time() - start:.0f} s)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["grid", "run"])
    args = parser.parse_args(argv)
    grid() if args.command == "grid" else run()


if __name__ == "__main__":
    main()
