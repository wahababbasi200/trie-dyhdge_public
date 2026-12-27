"""
isolated_edges.py
-----------------
Can any observable signal rank IBM-AML's unpatterned ("isolated") laundering?
Registered in docs/IBM_AML_ISOLATED_EDGES.md before any score was computed.

Unpatterned laundering is 45% of the corrected window's positive receivers, and every
model scored so far ranks it near chance (docs/IBM_AML_TYPOLOGY_RECALL_RESULTS_2026-11-01.md).
This probe asks whether the transaction itself, the sender's history, the receiver's
history or the pair's history carry signal for it. Gradient-boosted trees on causal
as-of features are fitted on the train window and scored on the validation window.
The transaction table is cut at minute 11716, so no test-period row is ever read.

Commands:
    groups     labels only: edge and receiver group sizes per window
    features   causal as-of features for every transaction up to minute 11716
    run        XGBoost per feature set and seed, validation scores
    analyze    metrics, Multi-PNA comparison, paired contrasts, checks I0-I2
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ibm_aml import typology_recall as tr  # noqa: E402
from src.provenance import atomic_json, json_hash, sha256  # noqa: E402

FINGERPRINT = tr.FINGERPRINT
TRAIN_END, VAL_END = 9535, 11716
OUTPUT_SCOPE = os.environ.get("TRIE_ISOLATED_OUTPUT",
                              f"results/ibm_aml/evaluations/{FINGERPRINT}/isolated_edges_v1")
CACHE_DIR = os.environ.get("TRIE_ISOLATED_CACHE", "data/processed/ibm_aml_isolated_cache")
ACCOUNTS_CSV = "data/ibm_aml/HI-Small_accounts.csv"
SEEDS = (42, 123, 456, 256, 789)
K = 1000
FORMATS = ("ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire")
ENTITY_TYPES = ("Corporation", "Partnership", "Sole Proprietorship", "Individual", "Country", "Direct")
NEGATIVE_FRACTION = 0.25          # negatives kept per fit; every positive is kept
XGB_PARAMS = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist",
                  max_bin=256, n_jobs=-1)
I1_MIN_AP = 0.10
I0_MIN_AUC = 0.90


# ── Groups (labels only) ─────────────────────────────────────────────────────

def attach_patterns(tx, matched):
    """Mark the transactions IBM's pattern file lists; unpatterned = laundering and not listed."""
    key = ["t", "src", "dst", "amt_key"]
    right = matched.assign(amt_key=matched["amt_recv"].round(2))[key].assign(is_pattern=np.int8(1))
    if right.duplicated(key).any():
        raise ValueError("Pattern keys are not unique")
    out = tx.assign(amt_key=tx["amt_recv"].round(2)).merge(right, on=key, how="left", validate="m:1")
    out["is_pattern"] = out["is_pattern"].fillna(0).astype(np.int8)
    if int(out["is_pattern"].sum()) != len(matched):
        raise ValueError("Pattern rows did not match one to one")
    if (out.loc[out["is_pattern"] == 1, "is_laundering"] != 1).any():
        raise ValueError("A pattern transaction is not labelled laundering")
    out["is_unpatterned"] = ((out["is_laundering"] == 1) & (out["is_pattern"] == 0)).astype(np.int8)
    return out.drop(columns="amt_key")


def load_tx(root=ROOT):
    """HI-Small up to the end of the validation window, with USD amounts and pattern flags."""
    from src.ibm_aml.preprocessing import add_reference_amounts, load_transactions
    tx = load_transactions()
    matched = tr.match_patterns(tx, tr.parse_patterns(Path(root) / tr.PATTERNS))
    tx = attach_patterns(tx, matched)
    tx, _ = add_reference_amounts(tx, TRAIN_END)
    tx = tx[tx["t"] <= VAL_END].sort_values(["t", "src", "dst"], kind="stable").reset_index(drop=True)
    return tx


def show_groups(root=ROOT):
    tx = load_tx(root)
    for name, lo, hi in (("train", -1, TRAIN_END), ("val", TRAIN_END, VAL_END)):
        w = tx[(tx["t"] > lo) & (tx["t"] <= hi)]
        print(f"{name}: {len(w):,} transactions, laundering {int(w.is_laundering.sum()):,}, "
              f"pattern {int(w.is_pattern.sum()):,}, unpatterned {int(w.is_unpatterned.sum()):,}, "
              f"unpatterned receivers {w.loc[w.is_unpatterned == 1, 'dst'].nunique():,}")


# ── Causal as-of features ────────────────────────────────────────────────────

def _exclusive_cumsum(frame, by, columns):
    """Per group, the running total of `columns` over earlier rows only (frame sorted by `by`, t)."""
    totals = frame.groupby(by, sort=False)[columns].cumsum()
    return totals - frame[columns]


def account_history(tx, fmt_codes):
    """For every (account, minute) with activity: counts, volumes, distinct counterparties and
    format mix over strictly EARLIER minutes, plus first and previous active minute."""
    n_fmt = len(FORMATS)
    sides = []
    for role, acct, cp in (("out", "src_id", "dst_id"), ("in", "dst_id", "src_id")):
        side = pd.DataFrame({"acct": tx[acct].to_numpy(), "t": tx["t"].to_numpy(),
                             "cp": tx[cp].to_numpy(), "amt": tx["amt_usd"].to_numpy(), "fmt": fmt_codes})
        first_pair = ~side.duplicated(["acct", "cp"])   # tx is time-sorted, so this is the first meeting
        side[f"n_{role}"] = 1
        side[f"vol_{role}"] = side["amt"]
        side[f"ncp_{role}"] = first_pair.astype(np.int64)
        for k in range(n_fmt):
            side[f"f{k}_{role}"] = (side["fmt"] == k).astype(np.int64)
        sides.append(side.drop(columns=["cp", "amt", "fmt"]))
    long = pd.concat(sides, ignore_index=True).fillna(0)
    value_cols = [c for c in long.columns if c not in ("acct", "t")]
    per_minute = long.groupby(["acct", "t"], sort=True)[value_cols].sum().reset_index()
    hist = _exclusive_cumsum(per_minute, "acct", value_cols)
    hist.insert(0, "acct", per_minute["acct"].to_numpy())
    hist.insert(1, "t", per_minute["t"].to_numpy())
    first = per_minute.groupby("acct")["t"].transform("min")
    prev = per_minute.groupby("acct")["t"].shift(1)
    hist["age"] = np.where(first < per_minute["t"], per_minute["t"] - first, -1)
    hist["since_prev"] = (per_minute["t"] - prev).fillna(-1).to_numpy()
    for role in ("out", "in"):
        n = hist[f"n_{role}"].clip(lower=1)
        for k in range(n_fmt):
            hist[f"f{k}_{role}"] = hist[f"f{k}_{role}"] / n
        hist[f"vol_{role}"] = np.log1p(hist[f"vol_{role}"])
    return hist


def pair_history(tx):
    """Earlier transactions from the same sender to the same receiver (strictly earlier minutes)."""
    per = tx.groupby(["src_id", "dst_id", "t"], sort=True).size().rename("n").reset_index()
    per["pair_prev"] = per.groupby(["src_id", "dst_id"])["n"].cumsum() - per["n"]
    return per.drop(columns="n")


def entity_table(root=ROOT):
    """Account key -> entity type and the number of accounts its entity holds (static attributes)."""
    acc = pd.read_csv(Path(root) / ACCOUNTS_CSV, dtype={"Bank ID": str, "Account Number": str, "Entity ID": str})
    acc["key"] = acc["Bank ID"].astype(int).astype(str) + "_" + acc["Account Number"]
    acc["etype"] = acc["Entity Name"].str.split(" #").str[0]
    unknown = set(acc["etype"]) - set(ENTITY_TYPES)
    if unknown:
        raise ValueError(f"Unknown entity types: {sorted(unknown)}")
    acc["entity_accounts"] = acc.groupby("Entity ID")["key"].transform("size")
    return acc.drop_duplicates("key").set_index("key")[["etype", "entity_accounts"]]


def build_features(tx, entities=None):
    """One row per transaction: F0 transaction fields, s_* sender and r_* receiver history,
    pair history, and static entity attributes. Column groups are listed in FEATURE_SETS."""
    ids, uniques = pd.factorize(pd.concat([tx["src"], tx["dst"]], ignore_index=True))
    tx = tx.assign(src_id=ids[:len(tx)], dst_id=ids[len(tx):])
    fmt = tx["fmt"].astype(str)
    unknown = set(fmt) - set(FORMATS)
    if unknown:
        raise ValueError(f"Unknown payment formats: {sorted(unknown)}")
    fmt_codes = fmt.map({f: i for i, f in enumerate(FORMATS)}).to_numpy()
    out = pd.DataFrame(index=tx.index)
    out["log_amt_usd"] = np.log1p(tx["amt_usd"].to_numpy())
    paid = tx["amt_paid"].to_numpy()
    out["round_unit"] = (np.round(paid * 100) % 100 == 0).astype(np.int8)
    out["round_hundred"] = (np.round(paid) % 100 == 0).astype(np.int8)
    for k, f in enumerate(FORMATS):
        out[f"fmt_{k}"] = (fmt_codes == k).astype(np.int8)
    out["cur_mismatch"] = (tx["curr_paid"].astype(str) != tx["curr_recv"].astype(str)).astype(np.int8)
    out["cross_bank"] = (tx["from_bank"].astype(str) != tx["to_bank"].astype(str)).astype(np.int8)
    out["self_loop"] = (tx["src"] == tx["dst"]).astype(np.int8)
    out["hour"] = tx["ts"].dt.hour.to_numpy()
    out["weekday"] = tx["ts"].dt.weekday.to_numpy()

    hist = account_history(tx, fmt_codes)
    hist_cols = [c for c in hist.columns if c not in ("acct", "t")]
    for prefix, key in (("s_", "src_id"), ("r_", "dst_id")):
        joined = tx[[key, "t"]].merge(hist, left_on=[key, "t"], right_on=["acct", "t"], how="left",
                                      validate="m:1")
        if joined[hist_cols].isna().any().any():
            raise ValueError("Account history missing for a transaction")
        for c in hist_cols:
            out[prefix + c] = joined[c].to_numpy()
    pairs = tx[["src_id", "dst_id", "t"]].merge(pair_history(tx), on=["src_id", "dst_id", "t"], how="left",
                                               validate="m:1")
    out["pair_prev"] = pairs["pair_prev"].to_numpy()
    out["pair_first"] = (out["pair_prev"] == 0).astype(np.int8)

    if entities is not None:
        for prefix, col in (("s_", "src"), ("r_", "dst")):
            keys = tx[col].str.split("_", n=1)
            keys = keys.str[0].str.lstrip("0").replace("", "0") + "_" + keys.str[1]
            ent = entities.reindex(keys.to_numpy())
            out[prefix + "entity_accounts"] = ent["entity_accounts"].fillna(-1).to_numpy()
            for k, e in enumerate(ENTITY_TYPES):
                out[f"{prefix}etype_{k}"] = (ent["etype"] == e).to_numpy().astype(np.int8)
            out[prefix + "entity_known"] = ent["etype"].notna().to_numpy().astype(np.int8)
    return out


def feature_sets(columns):
    """Nested sets: F0 transaction, F1 + sender, F2 + receiver and pair."""
    sender = [c for c in columns if c.startswith("s_")]
    receiver = [c for c in columns if c.startswith("r_")] + [c for c in ("pair_prev", "pair_first") if c in columns]
    base = [c for c in columns if c not in sender and c not in receiver]
    return {"F0": base, "F1": base + sender, "F2": base + sender + receiver}


def features(root=ROOT):
    root = Path(root)
    cache = root / CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    start = time.time()
    tx = load_tx(root)
    print(f"{len(tx):,} transactions up to minute {VAL_END} ({time.time() - start:.0f} s)", flush=True)
    feats = build_features(tx, entity_table(root))
    known = {p: float(feats[f"{p}entity_known"].mean()) for p in ("s_", "r_")}
    print(f"{feats.shape[1]} features ({time.time() - start:.0f} s); entity match rate {known}", flush=True)
    if min(known.values()) < 0.95:
        raise ValueError(f"Too few accounts matched to the accounts file: {known}")
    meta = tx[["t", "src", "dst", "is_laundering", "is_pattern", "is_unpatterned"]].copy()
    feats.to_parquet(cache / "features.parquet")
    meta.to_parquet(cache / "meta.parquet")
    record = {"rows": len(tx), "columns": list(feats.columns), "entity_match_rate": known,
              "features_sha256": sha256(cache / "features.parquet"), "meta_sha256": sha256(cache / "meta.parquet"),
              "source_sha256": sha256(root / "data/ibm_aml/HI-Small_Trans.csv"),
              "code_sha256": sha256(Path(__file__))}
    atomic_json(cache / "features.json", record)
    print(f"cached in {cache} ({time.time() - start:.0f} s)")
    return record


# ── Fits ─────────────────────────────────────────────────────────────────────

def fit_predict(X_train, y_train, X_val, seed):
    from xgboost import XGBClassifier
    rng = np.random.default_rng(seed)
    keep = (y_train == 1) | (rng.random(len(y_train)) < NEGATIVE_FRACTION)
    pos, neg = int(y_train[keep].sum()), int((y_train[keep] == 0).sum())
    model = XGBClassifier(**XGB_PARAMS, random_state=seed, scale_pos_weight=float(np.sqrt(neg / max(pos, 1))))
    model.fit(X_train[keep], y_train[keep])
    return model.predict_proba(X_val)[:, 1], model


def run(root=ROOT):
    root = Path(root)
    cache, out = root / CACHE_DIR, root / OUTPUT_SCOPE
    record = json.loads((cache / "features.json").read_text(encoding="utf-8"))
    for name in ("features", "meta"):
        if sha256(cache / f"{name}.parquet") != record[f"{name}_sha256"]:
            raise RuntimeError(f"{name}.parquet changed since it was built")
    feats, meta = pd.read_parquet(cache / "features.parquet"), pd.read_parquet(cache / "meta.parquet")
    train, val = (meta["t"] <= TRAIN_END).to_numpy(), ((meta["t"] > TRAIN_END) & (meta["t"] <= VAL_END)).to_numpy()
    sets = feature_sets(list(feats.columns))
    tasks = {f"unpatterned/{name}": ("is_unpatterned", "is_pattern", cols) for name, cols in sets.items()}
    tasks["pattern_control/F2"] = ("is_pattern", "is_unpatterned", sets["F2"])
    out.mkdir(parents=True, exist_ok=True)
    config = {"xgb": XGB_PARAMS, "negative_fraction": NEGATIVE_FRACTION, "seeds": list(SEEDS),
              "features": record["features_sha256"], "sets": {k: v for k, v in sets.items()}}
    atomic_json(out / "run_config.json", {**config, "config_hash": json_hash(config)})
    for task, (target, excluded, cols) in tasks.items():
        rows = train & (meta[excluded] == 0).to_numpy()          # the other laundering kind is left out
        X_tr, y_tr = feats.loc[rows, cols].to_numpy(np.float32), meta.loc[rows, target].to_numpy()
        X_va = feats.loc[val, cols].to_numpy(np.float32)
        for seed in SEEDS:
            target_file = out / task / f"seed_{seed}" / "val_scores.npz"
            if target_file.exists():
                continue
            start = time.time()
            scores, model = fit_predict(X_tr, y_tr, X_va, seed)
            target_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target_file, scores=scores.astype(np.float32))
            if seed == SEEDS[0]:
                gain = model.get_booster().get_score(importance_type="gain")
                named = {cols[int(k[1:])]: v for k, v in gain.items()}
                atomic_json(out / task / "gain_seed42.json", dict(sorted(named.items(), key=lambda x: -x[1])))
            print(f"{task} seed {seed}: {rows.sum():,} train rows, {time.time() - start:.0f} s", flush=True)


# ── Analysis ─────────────────────────────────────────────────────────────────

def edge_metrics(scores, y, keep):
    from sklearn.metrics import average_precision_score, roc_auc_score
    s, t = np.asarray(scores)[keep], np.asarray(y)[keep]
    return {"ap": float(average_precision_score(t, s)), "auc": float(roc_auc_score(t, s)),
            "prevalence": float(t.mean())}


def account_scores(edge_scores, dst, accounts):
    """Receiver instance score: max over the instance's received validation transactions."""
    series = pd.Series(np.asarray(edge_scores, dtype=np.float64)).groupby(np.asarray(dst)).max()
    aligned = series.reindex(accounts)
    if aligned.isna().any():
        raise ValueError("A validation instance received no scored transaction")
    return aligned.to_numpy()


def account_metrics(scores, positive, keep):
    from sklearn.metrics import average_precision_score
    s, y = np.asarray(scores)[keep], np.asarray(positive)[keep]
    return {"ap": float(average_precision_score(y, s)), "recall_at_1000": tr.recall_at_k(s, y, K)}


def analyze(root=ROOT):
    root = Path(root)
    cache, out = root / CACHE_DIR, root / OUTPUT_SCOPE
    meta = pd.read_parquet(cache / "meta.parquet")
    val = ((meta["t"] > TRAIN_END) & (meta["t"] <= VAL_END)).to_numpy()
    mval = meta[val].reset_index(drop=True)
    accounts, groups = tr.load_groups(root)["val"]
    unpat_pop = ~groups["R:pattern"]
    # Multi-PNA receiver scores, pinned by the typology study's inputs record.
    pins = json.loads((root / tr.OUTPUT_SCOPE / "inputs.json").read_text(encoding="utf-8"))["sha256"]
    # Known-sender rule (descriptive): senders involved in laundering during the closed train window.
    trw = meta[meta["t"] <= TRAIN_END]
    known = set(trw.loc[trw.is_laundering == 1, "src"]) | set(trw.loc[trw.is_laundering == 1, "dst"])
    flag = mval["src"].isin(known).to_numpy()

    rows = []
    for seed in SEEDS:
        bench = f"{tr.BENCHMARK}/seed_{seed}/predictions_val.npz"
        if sha256(root / bench) != pins[bench]:
            raise RuntimeError(f"{bench} differs from the typology study's pinned copy")
        pna = tr.load_scores(root, accounts, bench, "scores")
        rows.append({"seed": seed, "model": "MultiPNA_recv", "level": "account",
                     **account_metrics(pna, groups["R:none"], unpat_pop)})
        for task_dir in sorted((out / "unpatterned").iterdir()):
            name = task_dir.name
            scores = np.load(task_dir / f"seed_{seed}" / "val_scores.npz")["scores"]
            edge = edge_metrics(scores, mval["is_unpatterned"], (mval["is_pattern"] == 0).to_numpy())
            rows.append({"seed": seed, "model": name, "level": "edge", **edge})
            acc = account_scores(scores, mval["dst"], accounts)
            rows.append({"seed": seed, "model": name, "level": "account",
                         **account_metrics(acc, groups["R:none"], unpat_pop)})
            if name == "F2":
                boosted = account_scores(scores + flag.astype(np.float64), mval["dst"], accounts)
                rows.append({"seed": seed, "model": "F2+known_sender", "level": "account",
                             **account_metrics(boosted, groups["R:none"], unpat_pop)})
        control = np.load(out / "pattern_control" / "F2" / f"seed_{seed}" / "val_scores.npz")["scores"]
        rows.append({"seed": seed, "model": "pattern_control_F2", "level": "edge",
                     **edge_metrics(control, mval["is_pattern"], (mval["is_unpatterned"] == 0).to_numpy())})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_seed.csv", index=False)
    summary = frame.groupby(["level", "model"]).agg(["mean", "std"]).drop(columns="seed", level=0)
    summary.to_csv(out / "summary.csv")

    def series(model, level, metric):
        sub = frame[(frame.model == model) & (frame.level == level)].set_index("seed")
        return sub.loc[list(SEEDS), metric].to_numpy()

    from src.ibm_aml.multipna_view import paired
    contrasts = {
        "edge AP F1 - F0": paired(series("F1", "edge", "ap") - series("F0", "edge", "ap")),
        "edge AP F2 - F1": paired(series("F2", "edge", "ap") - series("F1", "edge", "ap")),
        "account AP F2 - MultiPNA": paired(series("F2", "account", "ap") - series("MultiPNA_recv", "account", "ap")),
    }
    rule = {"val_unpatterned_txns": int(mval["is_unpatterned"].sum()),
            "flagged_unpatterned_txns": int((flag & (mval["is_unpatterned"] == 1)).sum()),
            "flagged_normal_txns": int((flag & (mval["is_laundering"] == 0)).sum()),
            "normal_txns": int((mval["is_laundering"] == 0).sum())}
    checks = evaluate_checks(frame, contrasts)
    atomic_json(out / "checks.json", {"checks": checks, "contrasts": contrasts, "known_sender_rule": rule,
                                      "note": "Registered in docs/IBM_AML_ISOLATED_EDGES.md. Validation only; "
                                              "the test period is never read."})
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())
    print(json.dumps({"contrasts": contrasts, "known_sender_rule": rule, "checks": checks}, indent=1, default=float))
    return checks


def evaluate_checks(frame, contrasts):
    def mean(model, level, metric):
        return float(frame[(frame.model == model) & (frame.level == level)][metric].mean())

    i0 = mean("pattern_control_F2", "edge", "auc")
    i1_ap = mean("F2", "account", "ap")
    i1_vs = contrasts["account AP F2 - MultiPNA"]
    i2 = contrasts["edge AP F1 - F0"]
    return {
        "I0": {"pattern_control_auc": i0, "threshold": I0_MIN_AUC, "passed": i0 >= I0_MIN_AUC},
        "I1": {"F2_account_ap": i1_ap, "threshold": I1_MIN_AP, "vs_multipna": i1_vs["verdict"],
               "passed": bool(i1_ap >= I1_MIN_AP and i1_vs["verdict"] == "adds")},
        "I2": {"edge_ap_F1_minus_F0": i2["mean_delta_ap"], "verdict": i2["verdict"],
               "passed": i2["verdict"] == "adds"},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["groups", "features", "run", "analyze"])
    args = parser.parse_args(argv)
    {"groups": show_groups, "features": features, "run": run, "analyze": analyze}[args.command]()


if __name__ == "__main__":
    main()
