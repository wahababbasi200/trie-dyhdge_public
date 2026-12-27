"""
semantic_increment_paysim.py
----------------------------
PaySim part of docs/SEMANTIC_INCREMENT_ANALYSIS.md: which token family carries the semantic view's
increment over the temporal view (exploratory; PaySim's test split was read by earlier studies).

The registered BiLSTM (`src.temporal_encoder.training.train.train_bilstm`, unchanged) is trained on T's
12 registered per-event features, plus, per arm, the token families PaySim's tokenizer adds made explicit
as binary columns: SEG (3), sender- and receiver-balance relations (5 + 4), FREQ (3). The tokens are
rebuilt with the repo's own fitted thresholds (data/configs/*.json) and checked against
`src.semantic_encoder.data.tokenizer.build_account_sequence` on a random sample of accounts.

Commands:
    build                     arrays -> data/processed/semantic_increment/paysim_v1/ (git-ignored)
    train --arm A --seeds ..  one BiLSTM per seed -> results/analysis/semantic_increment_2026-11-21/paysim/
    tree                      HistGradientBoosting on pooled features (descriptive)
    report                    paired contrasts K1-K4 and the test table
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json, sha256  # noqa: E402
from src.semantic_encoder.data.preprocess import build_receiver_dataset, temporal_split  # noqa: E402
from src.semantic_encoder.data.segmentation import assign_segments  # noqa: E402

CSV = ROOT / "dataset" / "paysim.csv"
CACHE = ROOT / "data" / "processed" / "semantic_increment" / "paysim_v1"
OUT = ROOT / "results" / "analysis" / "semantic_increment_2026-11-21" / "paysim"
SEG_CFG = ROOT / "data" / "configs" / "segmentation_config.json"
TOK_CFG = ROOT / "data" / "configs" / "tokenizer_config.json"
SPLITS = ("train", "val", "test")
SEEDS = (42, 123, 456, 256, 789)
MAX_EVENTS = 30
BASE = 12
SEG_NAMES = ("SEG_MICRO", "SEG_REGULAR", "SEG_HEAVY")
SEND_NAMES = ("BAL_UNKNOWN", "BAL_NO_CHANGE", "BAL_EXACT_DEBIT", "BAL_OVER_DEBIT", "BAL_UNDER_DEBIT")
DEST_NAMES = ("BAL_UNKNOWN", "BAL_NO_CHANGE", "BAL_EXACT_CREDIT", "BAL_MISMATCH_CREDIT")
FREQ_NAMES = ("FREQ_LOW", "FREQ_MEDIUM", "FREQ_HIGH")
# column blocks of the cached per-event array
COLS = {"base": range(0, 12), "seg": range(12, 15), "bal": range(15, 24), "freq": range(24, 27)}
ARMS = {"T0": ("base",), "T+seg": ("base", "seg"), "T+bal": ("base", "bal"),
        "T+all": ("base", "seg", "bal", "freq")}
TOL = 1e-2


# ── Tokens, vectorised (same rules as src/semantic_encoder/data/tokenizer.py) ──

def sender_code(old, new, amount):
    tol = np.maximum(TOL, 1e-6 * amount)
    change = old - new
    out = np.full(len(old), 1, dtype=np.int8)                          # fall-through: NO_CHANGE
    out = np.where((0.0 < change) & (change < amount - tol), 4, out)  # UNDER
    out = np.where(change > amount + tol, 3, out)                      # OVER
    out = np.where(np.abs(change - amount) <= tol, 2, out)            # EXACT
    out = np.where((np.abs(change) < TOL) & (amount > TOL), 1, out)   # NO_CHANGE
    out = np.where((old == 0.0) & (new == 0.0), 0, out)               # UNKNOWN
    return out.astype(np.int8)


def dest_code(old, new, amount):
    tol = np.maximum(TOL, 1e-6 * amount)
    change = new - old
    out = np.full(len(old), 3, dtype=np.int8)                          # MISMATCH
    out = np.where(np.abs(change - amount) <= tol, 2, out)            # EXACT_CREDIT
    out = np.where((np.abs(change) < TOL) & (amount > TOL), 1, out)   # NO_CHANGE
    out = np.where((old == 0.0) & (new == 0.0), 0, out)               # UNKNOWN
    return out.astype(np.int8)


def load_events():
    df = pd.read_csv(CSV)
    if (len(df), int(df["isFraud"].sum())) != (6_362_620, 8_213):
        raise ValueError("dataset/paysim.csv is not the standard PaySim file")
    df = df[df["type"].isin({"TRANSFER", "CASH_OUT"})].copy()
    df = df.sort_values(["nameDest", "step"], kind="stable").reset_index(drop=True)
    return df


def build():
    start = time.time()
    df = load_events()
    accounts = build_receiver_dataset(df)
    parts = dict(zip(SPLITS, temporal_split(accounts)))
    seg_cfg = json.loads(SEG_CFG.read_text(encoding="utf-8"))
    thresholds = json.loads(TOK_CFG.read_text(encoding="utf-8"))["thresholds"]
    segment = assign_segments(accounts, seg_cfg)

    # last 30 events per receiver, oldest first
    rank = df.groupby("nameDest").cumcount(ascending=False).to_numpy()
    w = df[rank < MAX_EVENTS].reset_index(drop=True)
    acct_codes, acct_index = np.unique(w["nameDest"].to_numpy(), return_inverse=True)
    step = w["step"].to_numpy().astype(np.int64)
    first = np.r_[True, acct_index[1:] != acct_index[:-1]]
    amount, oo, no = w["amount"].to_numpy(), w["oldbalanceOrg"].to_numpy(), w["newbalanceOrig"].to_numpy()
    od, nd = w["oldbalanceDest"].to_numpy(), w["newbalanceDest"].to_numpy()

    feats = np.zeros((len(w), 27), dtype=np.float32)
    feats[:, 0] = np.log1p(amount)
    feats[:, 1] = np.log1p(oo)
    feats[:, 2] = np.log1p(no)
    feats[:, 3] = np.log1p(od)
    feats[:, 4] = np.log1p(nd)
    feats[:, 5] = no - oo
    feats[:, 6] = nd - od
    feats[:, 7] = np.clip(amount / (oo + 1.0), 0, 100)
    feats[:, 8] = (w["type"].to_numpy() == "TRANSFER")
    feats[:, 9] = (step % 24) / 24.0
    feats[:, 10] = (step // 24) / 30.0
    feats[:, 11] = np.where(first, 0, np.r_[0, np.diff(step)])
    seg_code = pd.Series(segment).reindex(w["nameDest"].to_numpy()).map(
        {s: k for k, s in enumerate(SEG_NAMES)}).to_numpy().astype(np.int8)
    s_code, d_code = sender_code(oo, no, amount), dest_code(od, nd, amount)
    key = acct_index.astype(np.int64) * 10_000 + step                   # sorted: account, then step
    if (np.diff(key) < 0).any():
        raise AssertionError("events are not ordered by account, then step")
    recent = (np.searchsorted(key, key, side="left")
              - np.searchsorted(key, key - thresholds["freq_lookback_steps"], side="left"))
    ft = thresholds["freq_thresholds"]
    f_code = np.where(recent <= ft[0], 0, np.where(recent <= ft[1], 1, 2)).astype(np.int8)
    feats[np.arange(len(w)), 12 + seg_code] = 1
    feats[np.arange(len(w)), 15 + s_code] = 1
    feats[np.arange(len(w)), 20 + d_code] = 1
    feats[np.arange(len(w)), 24 + f_code] = 1
    w = w.assign(seg_code=seg_code, s_code=s_code, d_code=d_code, f_code=f_code)
    verify_tokens(w, segment, thresholds)
    verify_base(w, feats)

    CACHE.mkdir(parents=True, exist_ok=True)
    slot = w.groupby("nameDest").cumcount().to_numpy()
    lengths_all = np.bincount(acct_index, minlength=len(acct_codes))
    record = {"split_counts": {}, "source_sha256": sha256(CSV)}
    for split, members in parts.items():
        ids = members.index.to_numpy()
        pos = pd.Index(acct_codes).get_indexer(ids)
        if (pos < 0).any():
            raise ValueError(f"{split}: account without events")
        lookup = np.full(len(acct_codes), -1, dtype=np.int64)
        lookup[pos] = np.arange(len(ids))
        rows = lookup[acct_index]
        keep = rows >= 0
        seq = np.zeros((len(ids), MAX_EVENTS, feats.shape[1]), dtype=np.float32)
        seq[rows[keep], slot[keep]] = feats[keep]
        labels = members["is_fraud_receiver"].to_numpy().astype(np.float32)
        np.save(CACHE / f"{split}_seq.npy", seq)
        np.savez(CACHE / f"{split}_meta.npz", lengths=lengths_all[pos].astype(np.int64), labels=labels,
                 ids=ids.astype(str))
        record["split_counts"][split] = {"accounts": int(len(ids)), "fraud": int(labels.sum())}
        print(f"{split}: {len(ids):,} accounts, {int(labels.sum()):,} fraud ({time.time() - start:.0f} s)", flush=True)
    # token facts on the train split only (descriptive; no model)
    tr = w[w["nameDest"].isin(parts["train"].index)]
    lab = parts["train"]["is_fraud_receiver"].reindex(tr["nameDest"].to_numpy()).to_numpy()
    facts = {}
    for name, col, names in (("sender_balance", "s_code", SEND_NAMES), ("receiver_balance", "d_code", DEST_NAMES),
                             ("freq", "f_code", FREQ_NAMES), ("segment", "seg_code", SEG_NAMES)):
        facts[name] = {str(y): {names[k]: float(np.mean(tr[col].to_numpy()[lab == y] == k)) for k in range(len(names))}
                       for y in (0, 1)}
    record["train_event_token_shares_by_label"] = facts
    atomic_json(CACHE / "build.json", record)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "build.json", record)
    print(json.dumps(facts, indent=1))


def verify_tokens(w, segment, thresholds, n=3000, seed=0):
    """Rebuilt tokens == the repo tokenizer's on n random accounts."""
    from src.semantic_encoder.data.tokenizer import build_account_sequence
    rng = np.random.default_rng(seed)
    pick = rng.choice(w["nameDest"].unique(), size=n, replace=False)
    sub = w[w["nameDest"].isin(pick)]
    bad = 0
    for acct, g in sub.groupby("nameDest", sort=False):
        tokens = build_account_sequence(g, segment[acct], thresholds, max_transactions=MAX_EVENTS,
                                        freq_lookback_steps=thresholds["freq_lookback_steps"])
        body = np.asarray(tokens[3:-1]).reshape(-1, 8)
        bad += tokens[2] != SEG_NAMES[g["seg_code"].iloc[0]]
        bad += int((body[:, 5] != np.asarray(FREQ_NAMES)[g["f_code"].to_numpy()]).sum())
        bad += int((body[:, 6] != np.asarray(SEND_NAMES)[g["s_code"].to_numpy()]).sum())
        bad += int((body[:, 7] != np.asarray(DEST_NAMES)[g["d_code"].to_numpy()]).sum())
    if bad:
        raise AssertionError(f"{bad} token mismatches against build_account_sequence")
    print(f"tokens match build_account_sequence on {n:,} accounts ({len(sub):,} events)", flush=True)


def verify_base(w, feats, n=3000, seed=1):
    """Rebuilt base features == sequence_builder._extract_raw_features on n random accounts."""
    from src.temporal_encoder.data.sequence_builder import _extract_raw_features
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(w["nameDest"].unique(), size=n, replace=False))
    mask = w["nameDest"].isin(pick).to_numpy()
    worst = 0.0
    for _, g in w[mask].groupby("nameDest", sort=False):
        worst = max(worst, float(np.abs(_extract_raw_features(g) - feats[g.index.to_numpy(), :BASE]).max()))
    if worst > 1e-3:
        raise AssertionError(f"base features differ from _extract_raw_features by {worst}")
    print(f"base features match _extract_raw_features on {n:,} accounts (max gap {worst:.2e})", flush=True)


# ── Training ─────────────────────────────────────────────────────────────────

def load_split(split, columns, scaler=None):
    from src.temporal_encoder.data.sequence_builder import SequenceData, StandardScalerPerFeature
    seq = np.load(CACHE / f"{split}_seq.npy", mmap_mode="r")
    meta = np.load(CACHE / f"{split}_meta.npz")
    x = np.ascontiguousarray(seq[:, :, columns])
    lengths = meta["lengths"]
    if scaler is None:
        scaler = StandardScalerPerFeature().fit(x, lengths)
    x = scaler.transform(x)
    x[np.arange(MAX_EVENTS)[None, :] >= lengths[:, None]] = 0.0
    return SequenceData(sequences=x, lengths=lengths, labels=meta["labels"], account_ids=list(meta["ids"])), scaler


def train(arm, seeds, threads):
    import torch
    from sklearn.metrics import average_precision_score
    from src.temporal_encoder.training.train import TemporalSequenceDataset, _predict, train_bilstm
    torch.set_num_threads(threads)
    columns = [c for block in ARMS[arm] for c in COLS[block]]
    data = {}
    data["train"], scaler = load_split("train", columns)
    for split in ("val", "test"):
        data[split], _ = load_split(split, columns, scaler)
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path = OUT / f"{arm}_seed{seed}.json"
        if path.exists():
            print(f"skip {path.name}", flush=True)
            continue
        start = time.time()
        model, history = train_bilstm(data["train"], data["val"], {}, seed, torch.device("cpu"))
        scores = {s: _predict(model, TemporalSequenceDataset(data[s]), torch.device("cpu"), 256) for s in ("val", "test")}
        result = {"arm": arm, "seed": seed, "columns": columns, "input_dim": len(columns),
                  "val_ap": float(average_precision_score(data["val"].labels, scores["val"])),
                  "test_ap": float(average_precision_score(data["test"].labels, scores["test"])),
                  "best_epoch": history["best_epoch"], "val_ap_by_epoch": history["val_pr_auc"],
                  "train_loss": history["train_loss"], "seconds": round(time.time() - start, 1),
                  "torch": torch.__version__}
        np.savez(CACHE / f"scores_{arm}_seed{seed}.npz", **scores)
        atomic_json(path, result)
        print(f"{arm} seed {seed}: val {result['val_ap']:.4f} test {result['test_ap']:.4f} "
              f"best epoch {history['best_epoch']} ({result['seconds']:.0f} s)", flush=True)


# ── Trees on pooled features (descriptive) ───────────────────────────────────

def pooled(split):
    seq = np.load(CACHE / f"{split}_seq.npy", mmap_mode="r")
    meta = np.load(CACHE / f"{split}_meta.npz")
    lengths = meta["lengths"]
    valid = (np.arange(MAX_EVENTS)[None, :] < lengths[:, None])[:, :, None]
    base = np.asarray(seq[:, :, :BASE], dtype=np.float64)
    last = base[np.arange(len(base)), lengths - 1]
    mean = (base * valid).sum(1) / lengths[:, None]
    mx = np.where(valid, base, -np.inf).max(1)
    mn = np.where(valid, base, np.inf).min(1)
    t = np.column_stack([mean, mx, mn, last, lengths])
    tok = np.asarray(seq[:, :, BASE:], dtype=np.float64)
    shares = (tok * valid).sum(1) / lengths[:, None]
    return {"T": t, "seg": shares[:, 0:3], "bal": shares[:, 3:12], "send": shares[:, 3:8], "dest": shares[:, 8:12],
            "freq": shares[:, 12:15]}, meta["labels"]


def tree():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    blocks = {s: pooled(s) for s in SPLITS}
    variants = {"T": ("T",), "T+seg": ("T", "seg"), "T+bal": ("T", "bal"), "T+send": ("T", "send"),
                "T+dest": ("T", "dest"), "T+freq": ("T", "freq"),
                "T+all": ("T", "seg", "bal", "freq"), "all-bal": ("T", "seg", "freq"), "tokens": ("seg", "bal", "freq")}
    rows = []
    for name, parts in variants.items():
        x = {s: np.column_stack([blocks[s][0][p] for p in parts]) for s in SPLITS}
        for seed in SEEDS:
            clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
                                                 early_stopping=True, validation_fraction=0.1, random_state=seed)
            clf.fit(x["train"], blocks["train"][1])
            rows.append({"variant": name, "seed": seed,
                         **{f"{s}_ap": float(average_precision_score(blocks[s][1], clf.predict_proba(x[s])[:, 1]))
                            for s in ("val", "test")}})
            print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "tree_per_seed.csv", index=False)
    tree_contrasts()


def tree_contrasts():
    frame = pd.read_csv(OUT / "tree_per_seed.csv")
    contrasts = {}
    from src.ibm_aml.multipna_view import paired
    for a, b in (("T+all", "T"), ("T+bal", "T"), ("T+send", "T"), ("T+dest", "T"), ("T+seg", "T"), ("T+freq", "T"),
                 ("T+all", "all-bal")):
        for s in ("val", "test"):
            d = frame[frame.variant == a].set_index("seed")[f"{s}_ap"] - frame[frame.variant == b].set_index("seed")[f"{s}_ap"]
            contrasts[f"{a} - {b} ({s})"] = paired(d.loc[list(SEEDS)].to_numpy())
    atomic_json(OUT / "tree_contrasts.json", contrasts)
    print(frame.groupby("variant")[["val_ap", "test_ap"]].mean().round(4))


# ── Report ───────────────────────────────────────────────────────────────────

def report():
    from src.ibm_aml.multipna_view import paired
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("T*_seed*.json"))]
    frame = pd.DataFrame(rows)[["arm", "seed", "val_ap", "test_ap", "best_epoch", "seconds"]]
    frame.to_csv(OUT / "bilstm_per_seed.csv", index=False)
    summary = frame.groupby("arm").agg(val_mean=("val_ap", "mean"), val_sd=("val_ap", "std"),
                                       test_mean=("test_ap", "mean"), test_sd=("test_ap", "std"), n=("seed", "size"))
    print(summary.round(4))
    out = {}
    for name, a, b in (("K1", "T+bal", "T0"), ("K2", "T+seg", "T0"), ("K3", "T+all", "T+bal"), ("T+all - T0", "T+all", "T0")):
        for s in ("val", "test"):
            x = frame[frame.arm == a].set_index("seed")[f"{s}_ap"]
            y = frame[frame.arm == b].set_index("seed")[f"{s}_ap"]
            common = [k for k in SEEDS if k in x.index and k in y.index]
            out[f"{name} {a} - {b} ({s})"] = paired((x.loc[common] - y.loc[common]).to_numpy())
    k1 = out["K1 T+bal - T0 (val)"]
    out["checks"] = {
        "K1 T+bal - T0 adds (val)": k1["verdict"] == "adds",
        "K2 T+seg - T0 not adds (val)": out["K2 T+seg - T0 (val)"]["verdict"] != "adds",
        "K3 T+all - T+bal not detected (val)": out["K3 T+all - T+bal (val)"]["verdict"] == "not detected",
        "K4 T+bal - T0 >= +0.02 (val)": k1["mean_delta_ap"] >= 0.02,
    }
    out["summary"] = summary.reset_index().to_dict(orient="records")
    atomic_json(OUT / "bilstm_contrasts.json", out)
    for k, v in out.items():
        if k not in ("summary",):
            print(k, v if k == "checks" else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build", "train", "tree", "tree-contrasts", "report"])
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args(argv)
    if a.command == "build":
        build()
    elif a.command == "train":
        train(a.arm, a.seeds, a.threads)
    elif a.command == "tree":
        tree()
    elif a.command == "tree-contrasts":
        tree_contrasts()
    else:
        report()


if __name__ == "__main__":
    main()
