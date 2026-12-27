"""
fit.py
------
Dataset-fit measurements for B4E (see .claude/skills/dataset-fit): labels, time,
sampling, graph, sequences and fields, plus a validation-only feasibility check.

Reads the integer tables written by prepare.py. Nothing here reads a test period:
the feasibility models are fitted on the train split and scored on validation.

Usage:
    python -m src.eth_phish.fit describe     # writes results/eth_phish/dataset_fit/fit.json
    python -m src.eth_phish.fit population   # only the shared population, its split and feasibility
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json  # noqa: E402

DATA = ROOT / "data" / "processed" / "eth_phish"
OUT = ROOT / "results" / "eth_phish" / "dataset_fit"
SPLITS = {"70_15_15": (0.70, 0.15), "60_20_20": (0.60, 0.20)}
DAY = 86400
MIN_ROWS, MAX_ROWS = 3, 10000


def population(labelled, tx):
    """BERT4ETH's account rule applied to BOTH classes: 3..10,000 transactions in the account's own
    files and at least one transaction sent. All but 85 normal accounts meet it (51 have more than
    10,000 transactions, 34 never sent); without it, "fewer than 3 transactions" (458 phishers, no
    normal account) or "never sent" (332 phishers, 34 normal accounts) would nearly identify phishers."""
    n = len(labelled)
    sent = np.bincount(tx["src"].to_numpy(), minlength=n)[:n]
    keep = (labelled["rows_own"].between(MIN_ROWS, MAX_ROWS)) & (sent[labelled.index.to_numpy()] >= 1)
    return labelled[keep].copy()


def quantiles(series, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    return {str(q): float(series.quantile(q)) for q in qs}


def first_activity_split(labelled, train_frac, val_frac):
    """Accounts ordered by first activity (ties by id); returns split names and the two boundaries."""
    order = labelled.sort_values(["first", "id"]).index
    n = len(order)
    cut1, cut2 = int(n * train_frac), int(n * (train_frac + val_frac))
    split = pd.Series("test", index=order)
    split.iloc[:cut1], split.iloc[cut1:cut2] = "train", "val"
    b1, b2 = int(labelled.loc[order[cut1 - 1], "first"]), int(labelled.loc[order[cut2 - 1], "first"])
    return split.reindex(labelled.index), b1, b2


def account_aggregates(tx, ids, cut):
    """Per account, aggregates over its transactions with timestamp <= cut (both directions)."""
    t = tx[tx["timestamp"] <= cut]
    out_side = t[t["src"].isin(ids)].assign(acct=lambda d: d["src"], is_in=0, cp=lambda d: d["dst"])
    in_side = t[t["dst"].isin(ids)].assign(acct=lambda d: d["dst"], is_in=1, cp=lambda d: d["src"])
    rows = pd.concat([out_side, in_side], ignore_index=True)
    rows["logv"] = np.log1p(rows["value_eth"])
    rows["zero"] = (rows["value_eth"] == 0).astype(np.int8)
    rows["call"] = (rows["method"] != 0).astype(np.int8)
    rows = rows.sort_values(["acct", "timestamp"])
    rows["gap"] = rows.groupby("acct")["timestamp"].diff()
    g = rows.groupby("acct")
    agg = pd.DataFrame({
        "n": g.size(), "n_in": g["is_in"].sum(),
        "ncp": g["cp"].nunique(),
        "logv_mean": g["logv"].mean(), "logv_max": g["logv"].max(),
        "zero_share": g["zero"].mean(), "call_share": g["call"].mean(),
        "gap_med": g["gap"].median(), "gap_min": g["gap"].min(),
        "first": g["timestamp"].min(), "last": g["timestamp"].max(),
    })
    ins = rows[rows["is_in"] == 1].groupby("acct")
    agg["ncp_in"] = ins["cp"].nunique()
    agg["logv_in_sum"] = ins["logv"].sum()
    outs = rows[rows["is_in"] == 0].groupby("acct")
    agg["ncp_out"] = outs["cp"].nunique()
    agg["logv_out_sum"] = outs["logv"].sum()
    agg["life_days"] = (agg["last"] - agg["first"]) / DAY
    agg["age_at_cut_days"] = (cut - agg["first"]) / DAY
    return agg.fillna(0)


def feasibility(tx, labelled, split, b1, b2):
    """Validation-only AP of two fixed XGBoost models: time-only and all aggregates."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from xgboost import XGBClassifier
    parts = {}
    for name, cut in (("train", b1), ("val", b2)):
        ids = labelled.index[split == name]
        agg = account_aggregates(tx, set(ids), cut).reindex(ids).fillna(0)
        agg["label"] = labelled.loc[ids, "label"].to_numpy()
        parts[name] = agg
    time_cols = ["first", "last", "life_days", "age_at_cut_days"]
    all_cols = [c for c in parts["train"].columns if c not in ("label", "first", "last")]
    result = {"val_prevalence": float(parts["val"]["label"].mean()),
              "val_positives": int(parts["val"]["label"].sum())}
    for name, cols in (("time_only", time_cols), ("aggregates_no_absolute_time", all_cols)):
        aps, aucs = [], []
        for seed in (42, 123, 456):
            model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, tree_method="hist", random_state=seed, n_jobs=-1)
            model.fit(parts["train"][cols], parts["train"]["label"])
            p = model.predict_proba(parts["val"][cols])[:, 1]
            aps.append(average_precision_score(parts["val"]["label"], p))
            aucs.append(roc_auc_score(parts["val"]["label"], p))
        result[name] = {"val_ap_mean": float(np.mean(aps)), "val_ap_sd": float(np.std(aps, ddof=1)),
                        "val_auc_mean": float(np.mean(aucs)), "columns": cols}
    hist = {}
    for name in ("train", "val"):
        p = parts[name]
        hist[name] = {str(lab): quantiles(p.loc[p.label == lab, "n"], (0.25, 0.5, 0.75, 0.9)) for lab in (0, 1)}
    result["history_length_at_cut"] = hist
    return result


def describe():
    tx = pd.read_parquet(DATA / "transactions.parquet")
    labelled = pd.read_parquet(DATA / "labelled.parquet").set_index("id")
    index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    methods = json.loads((DATA / "method_ids.json").read_text(encoding="utf-8"))["names"]
    fit = {"index": index}

    # Labels and sampling completeness
    by = labelled.groupby("label")
    fit["labels"] = {str(lab): {
        "accounts": int(len(g)),
        "rows_own_quantiles": quantiles(g["rows_own"]),
        "share_rows_own_eq_1": float((g["rows_own"] == 1).mean()),
        "share_lt_3": float((g["rows_own"] < 3).mean()),
        "share_ge_5": float((g["rows_own"] >= 5).mean()),
        "share_gt_10000": float((g["rows_own"] > 10000).mean()),
        "in_share": float(g["rows_in"].sum() / g["rows_own"].sum()),
        "life_days_median": float(((g["last"] - g["first"]) / DAY).median()),
        "share_table_rows_exceed_own": float((g["rows_table"] > g["rows_own"]).mean()),
        "share_table_rows_below_own": float((g["rows_table"] < g["rows_own"]).mean()),
    } for lab, g in by}
    b4e = labelled[(labelled.rows_own >= 3) & (labelled.rows_own <= 10000)]
    fit["bert4eth_filter_3_10000"] = {str(k): int(v) for k, v in b4e["label"].value_counts().items()}

    # Time
    labelled["first_q"] = pd.to_datetime(labelled["first"], unit="s").dt.to_period("Q").astype(str)
    tab = labelled.groupby(["first_q", "label"]).size().unstack(fill_value=0)
    tab["phisher_share"] = tab.get(1, 0) / tab.sum(axis=1)
    fit["first_activity_by_quarter"] = tab.reset_index().to_dict(orient="records")
    touch_ph = tx["src"].isin(labelled.index[labelled.label == 1]) | tx["dst"].isin(labelled.index[labelled.label == 1])
    fit["tx_time_quantiles"] = {
        name: [str(d) for d in pd.to_datetime(tx.loc[mask, "timestamp"].quantile([0, .01, .5, .99, 1]), unit="s").dt.date]
        for name, mask in (("touching_phishers", touch_ph), ("not_touching_phishers", ~touch_ph))}

    # Splits by first activity
    fit["splits"] = {}
    for name, (tr, va) in SPLITS.items():
        split, b1, b2 = first_activity_split(labelled, tr, va)
        counts = labelled.groupby(split)["label"].agg(["size", "sum", "mean"])
        fit["splits"][name] = {"boundaries": [str(pd.to_datetime(b, unit="s")) for b in (b1, b2)],
                               "counts": counts.reset_index().rename(columns={"index": "split"}).to_dict(orient="records")}

    # Graph
    lab = pd.read_parquet(DATA / "addresses.parquet")["label"].to_numpy()
    src, dst = tx["src"].to_numpy(), tx["dst"].to_numpy()
    valid = dst >= 0
    deg = np.bincount(np.r_[src, dst[valid]], minlength=len(lab))
    present = deg > 0
    both_labelled = valid & (lab[src] >= 0) & (lab[np.where(valid, dst, 0)] >= 0)
    ph_ph = valid & (lab[src] == 1) & (lab[np.where(valid, dst, 0)] == 1)
    pairs = pd.DataFrame({"a": np.r_[src[valid], dst[valid]], "b": np.r_[dst[valid], src[valid]]})
    pairs = pairs[lab[pairs["a"].to_numpy()] >= 0].drop_duplicates()
    pairs["la"] = lab[pairs["a"].to_numpy()]
    n_lab = pairs.groupby("b")["a"].transform("size")
    n_ph = pairs.assign(p=(pairs["la"] == 1).astype(int)).groupby("b")["p"].transform("sum")
    pairs["shared"] = n_lab >= 2
    pairs["other_phisher"] = (n_ph - (pairs["la"] == 1).astype(int)) >= 1
    per_acct = pairs.groupby("a").agg(la=("la", "first"), shared=("shared", "max"), other_ph=("other_phisher", "max"))
    fit["graph"] = {
        "addresses_present": int(present.sum()), "edges": int(len(tx)), "contract_creations": int((~valid).sum()),
        "degree_eq_1_share": float((deg[present] == 1).mean()), "degree_median": float(np.median(deg[present])),
        "edges_between_labelled": int(both_labelled.sum()), "phisher_phisher_edges": int(ph_ph.sum()),
        "labelled_share_with_shared_counterparty": {str(k): float(v) for k, v in per_acct.groupby("la")["shared"].mean().items()},
        "labelled_share_sharing_counterparty_with_a_phisher": {str(k): float(v) for k, v in per_acct.groupby("la")["other_ph"].mean().items()},
        "counterparty_labelled_degree_quantiles": quantiles(pairs.groupby("b")["a"].size()),
    }

    # Fields by class (rows of each labelled account's own history)
    side = pd.concat([pd.DataFrame({"acct": src, "dir": "out", "method": tx["method"], "v": tx["value_eth"]}),
                      pd.DataFrame({"acct": dst, "dir": "in", "method": tx["method"], "v": tx["value_eth"]})])
    side = side[side["acct"] >= 0]
    side["label"] = lab[side["acct"].to_numpy()]
    side = side[side["label"] >= 0]
    fields = {}
    for (lbl, d), g in side.groupby(["label", "dir"]):
        top = g["method"].value_counts(normalize=True).head(5)
        fields[f"{lbl}_{d}"] = {"rows": int(len(g)), "plain_transfer_share": float((g["method"] == 0).mean()),
                                "zero_value_share": float((g["v"] == 0).mean()),
                                "value_eth_quantiles": quantiles(g["v"], (0.1, 0.5, 0.9)),
                                "top_methods": {methods[m] if m < len(methods) else "other": float(s) for m, s in top.items()}}
    fit["fields"] = fields

    # Feasibility on validation (70/15/15, unfiltered: kept for the record of the shortcuts)
    split, b1, b2 = first_activity_split(labelled, *SPLITS["70_15_15"])
    fit["feasibility_70_15_15"] = feasibility(tx, labelled, split, b1, b2)

    # The population both classes share, its 60/20/20 split and feasibility
    pop = population(labelled, tx)
    fit["population"] = {str(k): int(v) for k, v in pop["label"].value_counts().items()}
    split, b1, b2 = first_activity_split(pop, *SPLITS["60_20_20"])
    counts = pop.groupby(split)["label"].agg(["size", "sum", "mean"])
    fit["population_split_60_20_20"] = {"boundaries": [str(pd.to_datetime(b, unit="s")) for b in (b1, b2)],
                                        "counts": counts.reset_index().rename(columns={"index": "split"}).to_dict(orient="records")}
    fit["feasibility_population_60_20_20"] = feasibility(tx, pop, split, b1, b2)

    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "fit.json", fit)
    print(json.dumps(fit, indent=1, default=str))
    return fit


def population_only():
    """Recompute just the population, its split and feasibility; merge into an existing fit.json."""
    tx = pd.read_parquet(DATA / "transactions.parquet")
    labelled = pd.read_parquet(DATA / "labelled.parquet").set_index("id")
    fit = json.loads((OUT / "fit.json").read_text(encoding="utf-8"))
    pop = population(labelled, tx)
    fit["population"] = {str(k): int(v) for k, v in pop["label"].value_counts().items()}
    split, b1, b2 = first_activity_split(pop, *SPLITS["60_20_20"])
    counts = pop.groupby(split)["label"].agg(["size", "sum", "mean"])
    fit["population_split_60_20_20"] = {"boundaries": [str(pd.to_datetime(b, unit="s")) for b in (b1, b2)],
                                        "counts": counts.reset_index().rename(columns={"index": "split"}).to_dict(orient="records")}
    fit["feasibility_population_60_20_20"] = feasibility(tx, pop, split, b1, b2)
    atomic_json(OUT / "fit.json", fit)
    print(json.dumps({k: fit[k] for k in ("population", "population_split_60_20_20",
                                          "feasibility_population_60_20_20")}, indent=1, default=str))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["describe", "population"])
    args = parser.parse_args(argv)
    describe() if args.command == "describe" else population_only()


if __name__ == "__main__":
    main()
