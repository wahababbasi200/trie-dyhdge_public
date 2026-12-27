"""
baselines.py
------------
Tree, linear and count baselines for the SAML-D three-view study (docs/SAML_D_THREE_VIEW.md).

    xgb_hop    XGBoost on own-activity aggregates of the window plus one hop of counterparty
               statistics: the strongest simple comparator (validation AP 0.97 in the dataset
               review, receiver unit). Its configuration comes from a 12-point grid chosen by
               mean validation AP over two seeds; nothing is chosen on test
    xgb_own    the same configuration on the window's own-activity aggregates only
    xgb_w30    the same configuration on aggregates of the last 30 events only, the events the
               BiLSTM and BERT read (matched information)
    lr_hop     logistic regression on signed-log, standardised own + hop aggregates
    count_n    nothing fitted: the number of events in the window (positives are far more active)

Five seeds each (count_n is seed-independent and is written once per seed so it pairs like the
others). Scores for validation and test go to
results/saml_d/three_view_v1/baselines/<model>/seed_<s>/predictions.npz in float64.

Run in a process that has not imported torch: torch changes XGBoost's results (measured on B4E).

Commands:
    grid       the XGBoost configuration search (validation only)
    run        every baseline for every seed (runs the grid first if it has not run)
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

INPUTS = ROOT / "data" / "processed" / "saml_d" / "v1"
SCOPE = ROOT / "results" / "saml_d" / "three_view_v1"
SEEDS = (42, 123, 456, 256, 789)
GRID_SEEDS = (42, 123)
GRID = {"max_depth": (4, 6, 8), "learning_rate": (0.05, 0.1), "min_child_weight": (1, 5)}
XGB_FIXED = dict(n_estimators=1000, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                 eval_metric="aucpr", early_stopping_rounds=50, n_jobs=-1)
LR = dict(C=1.0, class_weight="balanced", max_iter=3000)
MODELS = ("xgb_hop", "xgb_own", "xgb_w30", "lr_hop", "count_n")


def require_torch_free(allow=False):
    if "torch" in sys.modules and not allow:
        raise RuntimeError("Run the baselines in a process without torch: importing torch changes "
                           "XGBoost's results (python -m src.saml_d.baselines run)")


def environment():
    import os
    import sklearn
    import xgboost
    return {"xgboost": xgboost.__version__, "scikit_learn": sklearn.__version__, "cpu_count": os.cpu_count(),
            "torch_loaded": "torch" in sys.modules}


def columns(frame):
    feats = [c for c in frame.columns if c not in ("sample_id", "split", "label")]
    hop = [c for c in feats if c.startswith("hop_")]
    w30 = [c for c in feats if c.startswith("w30_")]
    own = [c for c in feats if c not in hop and c not in w30]
    return {"own": own, "w30": w30, "hop": own + hop}


def load(inputs=INPUTS):
    inputs = Path(inputs)
    record = json.loads((inputs / "inputs.json").read_text(encoding="utf-8"))
    if sha256(inputs / "aggregates.parquet") != record["files"]["aggregates.parquet"]:
        raise RuntimeError("aggregates.parquet changed since the inputs were built")
    agg = pd.read_parquet(inputs / "aggregates.parquet")
    parts = {s: agg[agg["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return parts, columns(agg), record


def xgb(params, seed):
    from xgboost import XGBClassifier
    return XGBClassifier(**XGB_FIXED, **params, random_state=seed)


def fit_xgb(parts, cols, params, seed, score=("val", "test")):
    """Early stopping on validation AP (aucpr); test is only scored."""
    model = xgb(params, seed)
    model.fit(parts["train"][cols], parts["train"]["label"],
              eval_set=[(parts["val"][cols], parts["val"]["label"])], verbose=False)
    return model, {s: model.predict_proba(parts[s][cols])[:, 1] for s in score}


def grid(parts=None, cols=None, out=None, allow_torch=False):
    require_torch_free(allow_torch)
    if parts is None:
        parts, cols, _ = load()
    out = Path(out or SCOPE / "baselines")
    rows, keys = [], list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        params = dict(zip(keys, values))
        aps = []
        for seed in GRID_SEEDS:
            t0 = time.time()
            _, scores = fit_xgb(parts, cols["hop"], params, seed, score=("val",))
            aps.append(M.average_precision(parts["val"]["label"], scores["val"]))
        rows.append({**params, "val_ap_mean": float(np.mean(aps)), "val_aps": aps})
        print(f"  {params}: val AP {np.mean(aps):.4f} ({time.time() - t0:.0f} s per fit)", flush=True)
    best = max(rows, key=lambda r: r["val_ap_mean"])
    chosen = {k: best[k] for k in keys}
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "xgb_grid.json", {"grid": rows, "chosen": chosen, "features": "own + hop",
                                        "rule": f"max mean validation AP over seeds {list(GRID_SEEDS)}; test never scored"})
    print(f"chosen {chosen}")
    return chosen


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def run(inputs=INPUTS, scope=SCOPE, allow_torch=False, seeds=SEEDS):
    require_torch_free(allow_torch)
    parts, cols, record = load(inputs)
    out = Path(scope) / "baselines"
    grid_file = out / "xgb_grid.json"
    chosen = (json.loads(grid_file.read_text(encoding="utf-8"))["chosen"] if grid_file.exists()
              else grid(parts, cols, out, allow_torch))
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    config = {"xgb": {**XGB_FIXED, **chosen}, "lr": LR, "columns": cols, "count_n": "column n (window events)",
              "inputs": record["files"]["aggregates.parquet"]}
    atomic_json(out / "config.json", {**config, "config_hash": json_hash(config), "environment": environment()})
    features = {"xgb_hop": cols["hop"], "xgb_own": cols["own"], "xgb_w30": cols["w30"], "lr_hop": cols["hop"]}
    for name in MODELS:
        for seed in seeds:
            target = out / name / f"seed_{seed}" / "predictions.npz"
            if target.exists():
                continue
            start = time.time()
            extra = {}
            if name.startswith("xgb"):
                model, scores = fit_xgb(parts, features[name], chosen, seed)
                extra = {"best_iteration": int(model.best_iteration)}
            elif name == "lr_hop":
                model = make_pipeline(FunctionTransformer(signed_log), StandardScaler(),
                                      LogisticRegression(**LR, random_state=seed))
                model.fit(parts["train"][features[name]], parts["train"]["label"])
                scores = {s: model.predict_proba(parts[s][features[name]])[:, 1] for s in ("val", "test")}
            else:
                scores = {s: parts[s]["n"].to_numpy(np.float64) for s in ("val", "test")}
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **{f"{s}_scores": np.asarray(scores[s], dtype=np.float64) for s in scores},
                                **{f"{s}_account_ids": parts[s]["sample_id"].to_numpy() for s in scores},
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
