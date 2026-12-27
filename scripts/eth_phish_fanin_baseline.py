"""Exploratory, not registered: how far a single unfitted count goes on B4E, and how the splits
differ in history truncation and activity.

The count is `ncp_in`, an account's number of distinct incoming counterparties before its cut.
It was named the strongest single feature on the TRAIN split on 2026-11-04 (notebook 19), before
any test score was read. Nothing is fitted here; the test split had already been read when this
was written, so every number is exploratory.

Reads the v1 inputs, the indexed transactions and the three_view_v2 per-seed file. Writes
results/analysis/review_2026-11-10/eth_phish_fanin_baseline.json and prints it.

    .\\.venv310\\Scripts\\python.exe scripts/eth_phish_fanin_baseline.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eth_phish import metrics as M  # noqa: E402
from src.provenance import atomic_json, sha256  # noqa: E402

DATA = ROOT / "data/processed/eth_phish"
INPUTS = DATA / "v1"
SCOPE = ROOT / "results/eth_phish/three_view_v2"
OUT = ROOT / "results/analysis/review_2026-11-10/eth_phish_fanin_baseline.json"
SEEDS = [42, 123, 456, 256, 789]
SPLITS = ("train", "val", "test")
COUNTS = ("ncp_in", "w30_ncp_in", "n_in", "n")
MODELS = ("STG", "TG", "G", "SG", "ST", "T", "S", "lr", "rf", "xgb_w30", "xgb_full")


def tie_bounds(labels, scores, k):
    """Precision at k with tied scores ordered positives-first and positives-last."""
    best = labels[np.lexsort((-labels, -scores))][:k].mean()
    worst = labels[np.lexsort((labels, -scores))][:k].mean()
    return float(best), float(worst)


def count_baselines(agg):
    out = {}
    for col in COUNTS:
        out[col] = {}
        for split in SPLITS:
            d = agg[agg["split"] == split]
            y, s = d["label"].to_numpy().astype(int), d[col].to_numpy(np.float64)
            entry = {"ap": M.average_precision(y, s), "prevalence": float(y.mean())}
            entry["lift"] = entry["ap"] / entry["prevalence"]
            for k in M.BUDGETS:
                best, worst = tie_bounds(y, s, k)
                entry[f"p_at_{k}_ties_best"], entry[f"p_at_{k}_ties_worst"] = best, worst
                entry[f"r_at_{k}_ties_worst"] = worst * k / int(y.sum())
            out[col][split] = entry
    return out


def contrasts(agg_baseline):
    frame = pd.read_csv(SCOPE / "per_seed.csv")
    out = {}
    for split in ("val", "test"):
        pivot = frame[frame.split == split].pivot(index="seed", columns="model", values="ap").loc[SEEDS]
        base = agg_baseline["ncp_in"][split]["ap"]
        for model in MODELS:
            out[f"{split}: {model} - ncp_in"] = M.paired((pivot[model] - base).to_numpy())
    return out


def activity(agg):
    out = {}
    for split in SPLITS:
        d = agg[agg["split"] == split]
        entry = {}
        for name, lab in (("phisher", 1), ("normal", 0)):
            c = d[d["label"] == lab]
            entry[name] = {"accounts": int(len(c)), "median_events": float(c["n"].median()),
                           "median_distinct_senders": float(c["ncp_in"].median()),
                           "share_30_or_more_events": float((c["n"] >= 30).mean()),
                           "share_fewer_than_3_events": float((c["n"] < 3).mean())}
        out[split] = entry
    return out


def after_cut(accounts, tx):
    """Share of each account's own events that fall after its history cut."""
    ids = accounts.index.to_numpy()
    sent = tx.loc[tx["src"].isin(ids), ["src", "timestamp"]].rename(columns={"src": "acct"})
    got = tx.loc[tx["dst"].isin(ids) & (tx["dst"] != tx["src"]), ["dst", "timestamp"]].rename(columns={"dst": "acct"})
    ev = pd.concat([sent, got], ignore_index=True)
    ev["after"] = ev["timestamp"].to_numpy() > accounts["cut"].reindex(ev["acct"].to_numpy()).to_numpy()
    per = ev.groupby("acct")["after"].agg(["sum", "size"]).reindex(ids)
    share = per["sum"] / per["size"]
    out = {}
    for (split, label), index in accounts.groupby(["split", "label"]).groups.items():
        out[f"{split}, label {label}"] = {"accounts": int(len(index)),
                                          "any_event_after_cut": float((per.loc[index, "sum"] > 0).mean()),
                                          "mean_share_of_events_after_cut": float(share.loc[index].mean())}
    return out


def tie_check():
    """Rows are ordered by account id and phishers have the lowest ids, so position-stable
    tie-breaking would favour phishers. Counts the saved prediction sets where it changes P@k."""
    changed, files = [], 0
    paths = [SCOPE / "fusion" / m / f"seed_{s}" / "predictions.npz" for m in MODELS[:7] for s in SEEDS]
    paths += [SCOPE / "baselines" / m / f"seed_{s}" / "predictions.npz" for m in MODELS[7:] for s in SEEDS]
    for path in paths:
        data = np.load(path)
        files += 1
        for split in ("val", "test"):
            y, s = data[f"{split}_labels"].astype(int), data[f"{split}_scores"].astype(np.float64)
            for k in M.BUDGETS:
                best, worst = tie_bounds(y, s, k)
                if best != worst:
                    changed.append({"file": path.relative_to(ROOT).as_posix(), "split": split, "k": k,
                                    "best": best, "worst": worst})
    return {"prediction_files": files, "cases_where_tie_order_changes_p_at_k": changed}


def main():
    agg = pd.read_parquet(INPUTS / "aggregates.parquet")
    accounts = pd.read_parquet(INPUTS / "accounts.parquet").set_index("account_id")
    tx = pd.read_parquet(DATA / "transactions.parquet", columns=["src", "dst", "timestamp"])
    baselines = count_baselines(agg)
    result = {"note": "Exploratory, not registered; computed after the test split was read. Nothing is fitted.",
              "inputs": {"aggregates.parquet": sha256(INPUTS / "aggregates.parquet"),
                         "accounts.parquet": sha256(INPUTS / "accounts.parquet"),
                         "per_seed.csv": sha256(SCOPE / "per_seed.csv")},
              "count_baselines": baselines, "contrasts_ap_against_ncp_in": contrasts(baselines),
              "activity_before_cut": activity(agg), "events_after_cut": after_cut(accounts, tx),
              "tie_check": tie_check()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT, result)
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
