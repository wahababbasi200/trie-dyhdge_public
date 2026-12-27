"""
inputs.py
---------
Experiment inputs for the SAML-D three-view study, registered in docs/SAML_D_THREE_VIEW.md.

Built from raw.py's integer table:

    periods    five periods of equal transaction count (20% each, by time). Period 0 is
               history only; samples come from periods 1-2 (train), 3 (validation) and
               4 (test, the last 20%, never modelled before this study)
    samples    one per (account, period) for every account with a transaction in that period.
               Label 1 if the account sends or receives a laundering transaction in the period
    window     a sample sees its own period and the one before it: two periods of equal length
               for every split, so counts and graph statistics have the same scale everywhere
    aggregates per-sample features over the window (own activity), over the last 30 events
               (matched information for the sequence views), and one hop of counterparty
               statistics in the window (the strongest simple comparator)
    temporal   the last 30 events of the window as numeric vectors (BiLSTM)
    semantic   the SAME 30 events as domain tokens (BERT), so S - T measures the representation
    graph      every transaction as a directed edge with features; a sample's snapshot is the
               edges of its window (structural.py builds it at train time)

`typology` names the label and is never written into a model input. typology.parquet carries it
for the analysis only (recall by typology); the model inputs are checked against it.

Outputs under data/processed/saml_d/v1/ (refuses to overwrite unless --overwrite):
    split_config.json, samples.parquet, typology.parquet, aggregates.parquet,
    temporal/{split}_sequences.npz, temporal/scaler.npz, temporal/feature_names.json,
    semantic/{split}_tokenized.parquet, semantic/tokenizer_config.json,
    graph/edges.npz, inputs.json (sha256 of every file)

Commands:
    build     write every input
    verify    check every file against inputs.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json, sha256  # noqa: E402
from src.saml_d.raw import PAYMENT_TYPES  # noqa: E402

DATA = ROOT / "data" / "processed" / "saml_d"
OUT = DATA / "v1"
SPLITS = ("train", "val", "test")
N_PERIODS = 5
SAMPLE_PERIODS = {"train": (1, 2), "val": (3,), "test": (4,)}
SPLIT_OF_PERIOD = {p: s for s, ps in SAMPLE_PERIODS.items() for p in ps}
MAX_EVENTS = 30
AMOUNT_QUANTILES = (0.20, 0.50, 0.80, 0.95)
DAY = 86400
GAP_EDGES = (60, 3600, DAY, 7 * DAY)          # < 1 min, < 1 h, < 1 day, < 1 week, longer
GAP_TOKENS = ("GAP_FIRST", "GAP_MINUTE", "GAP_HOUR", "GAP_DAY", "GAP_WEEK", "GAP_LONG")
AMOUNT_TOKENS = ("AMT_VERY_LOW", "AMT_LOW", "AMT_MEDIUM", "AMT_HIGH", "AMT_VERY_HIGH")
PAY_NAMES = tuple(p.lower().replace(" ", "_").replace("-", "_") for p in PAYMENT_TYPES)
PAY_TOKENS = tuple(f"PAY_{p.upper()}" for p in PAY_NAMES)
XB_TOKENS = ("XB_NONE", "XB_LOCATION", "XB_CURRENCY", "XB_BOTH")    # index = cross + 2 * ccy_diff
CP_TOKENS = ("CP_REPEAT", "CP_NEW")
NOW_TOKEN = "PERIOD_NOW"                      # once per sequence, before the first label-period event
SPECIALS = ("[CLS]", "[SEP]", "[PAD]", "[MASK]", "[TXN]")
VOCAB = (SPECIALS + ("DIR_IN", "DIR_OUT") + AMOUNT_TOKENS + PAY_TOKENS + XB_TOKENS + GAP_TOKENS + CP_TOKENS
         + (NOW_TOKEN,))
TOKENS_PER_EVENT = 7
MAX_LENGTH = 216                               # 2 + 1 + 7 * 30 = 213, rounded up to a multiple of 8
FEATURE_NAMES = (["direction_in", "log_amount"] + [f"pay_{p}" for p in PAY_NAMES]
                 + ["cross_border", "currency_diff", "new_counterparty", "log_gap", "is_first", "in_label_period"])
EDGE_FEATURE_NAMES = ["log_amount"] + [f"pay_{p}" for p in PAY_NAMES] + ["cross_border", "currency_diff"]
FORBIDDEN = ("typology", "laundering_type")    # must never appear in a model input


# ── Periods, samples, events ─────────────────────────────────────────────────

def period_bounds(ts, n_periods=N_PERIODS):
    """Boundary timestamps at equal transaction-count quantiles and each row's period.
    A row at a boundary second goes to the later period."""
    ts = np.asarray(ts)
    n = len(ts)
    bounds = ts[[int(q * n) for q in np.arange(1, n_periods) / n_periods]]
    return bounds, np.searchsorted(bounds, ts, side="right").astype(np.int8)


def window_rows(period, k):
    """Row range [lo, hi) of periods k-1 and k (rows are time-ordered, so periods are contiguous)."""
    rows = np.flatnonzero((period == k - 1) | (period == k))
    if len(rows) == 0 or rows[-1] - rows[0] + 1 != len(rows):
        raise ValueError(f"Periods {k - 1}-{k} are not one contiguous block of rows")
    return int(rows[0]), int(rows[-1]) + 1


def period_samples(w, k):
    """Accounts with a transaction in period k (sorted), their label, and analysis-only fields."""
    now = w["period"].to_numpy() == k
    src, dst = w["src"].to_numpy(), w["dst"].to_numpy()
    active = np.unique(np.r_[src[now], dst[now]])
    bad = now & (w["label"].to_numpy() == 1)
    recv, send = np.unique(dst[bad]), np.unique(src[bad])
    label = (np.isin(active, recv) | np.isin(active, send)).astype(np.int8)
    return active, label, recv, send


def events_table(w, active, k):
    """One row per (sample account, transaction) in the window, both directions, time-ordered
    (file order breaks ties). A self-transfer is one OUT event."""
    keep = ["row", "ts", "amount", "pay", "cross", "ccy_diff", "period"]
    src, dst = w["src"].to_numpy(), w["dst"].to_numpy()
    out = w.loc[np.isin(src, active), keep].assign(acct=src[np.isin(src, active)], cp=dst[np.isin(src, active)],
                                                   direction_in=np.int8(0))
    m_in = np.isin(dst, active) & (dst != src)
    inn = w.loc[m_in, keep].assign(acct=dst[m_in], cp=src[m_in], direction_in=np.int8(1))
    ev = pd.concat([out, inn], ignore_index=True)
    ev = ev.iloc[np.lexsort((ev["direction_in"].to_numpy(), ev["row"].to_numpy(), ev["acct"].to_numpy()))]
    ev = ev.reset_index(drop=True)
    same = np.r_[False, ev["acct"].to_numpy()[1:] == ev["acct"].to_numpy()[:-1]]
    gap = np.r_[np.nan, np.diff(ev["ts"].to_numpy()).astype(np.float64)]
    ev["gap"] = np.where(same, gap, np.nan)
    ev["new_cp"] = (~ev.duplicated(["acct", "cp"])).astype(np.int8)
    ev["now"] = (ev["period"].to_numpy() == k).astype(np.int8)
    ev["log_amt"] = np.log1p(ev["amount"].to_numpy())
    return ev.drop(columns=["period"])


def last_events(ev, n=MAX_EVENTS):
    """The most recent n events of each account, still oldest first."""
    rank = ev.groupby("acct").cumcount(ascending=False)
    return ev[rank.to_numpy() < n].reset_index(drop=True)


# ── Views ────────────────────────────────────────────────────────────────────

def fit_amount_edges(train_window_events):
    return [float(train_window_events["amount"].quantile(q)) for q in AMOUNT_QUANTILES]


def amount_bin(value, edges):
    """0..4 = quantile bins of the train window amounts (SAML-D has no zero amounts)."""
    return np.searchsorted(np.asarray(edges), np.asarray(value), side="right").clip(0, 4).astype(np.int8)


def gap_bin(gap):
    gap = np.asarray(gap, dtype=np.float64)
    out = 1 + np.searchsorted(np.asarray(GAP_EDGES, dtype=np.float64), np.nan_to_num(gap), side="right")
    return np.where(np.isnan(gap), 0, out).astype(np.int8)


def numeric_events(ev):
    """Per event, the FEATURE_NAMES vector."""
    pays = np.eye(len(PAY_NAMES), dtype=np.float32)[ev["pay"].to_numpy()]
    return np.column_stack([
        ev["direction_in"].to_numpy(np.float32),
        ev["log_amt"].to_numpy(np.float32),
        pays,
        ev["cross"].to_numpy(np.float32),
        ev["ccy_diff"].to_numpy(np.float32),
        ev["new_cp"].to_numpy(np.float32),
        np.log1p(ev["gap"].fillna(0).to_numpy()).astype(np.float32),
        ev["gap"].isna().to_numpy().astype(np.float32),
        ev["now"].to_numpy(np.float32),
    ])


def event_tokens(ev, edges):
    """Per event, its 7 tokens as one string; NOW_TOKEN precedes each account's first event of the
    label period, so S sees the same period information as T's in_label_period flag."""
    direction = np.where(ev["direction_in"].to_numpy() == 1, "DIR_IN", "DIR_OUT")
    amount = np.asarray(AMOUNT_TOKENS)[amount_bin(ev["amount"].to_numpy(), edges)]
    pay = np.asarray(PAY_TOKENS)[ev["pay"].to_numpy()]
    xb = np.asarray(XB_TOKENS)[ev["cross"].to_numpy() + 2 * ev["ccy_diff"].to_numpy()]
    gap = np.asarray(GAP_TOKENS)[gap_bin(ev["gap"].to_numpy())]
    cp = np.asarray(CP_TOKENS)[ev["new_cp"].to_numpy()]
    now = ev["now"].to_numpy() == 1
    first_now = now & (ev.groupby("acct")["now"].cumsum().to_numpy() == 1)
    lead = np.where(first_now, NOW_TOKEN + " [TXN]", "[TXN]")
    return pd.Series([" ".join(p) for p in zip(lead, direction, amount, pay, xb, gap, cp)], index=ev.index)


def sequences(window, ids, sample_ids):
    """Padded (n, MAX_EVENTS, d) numeric sequences of the accounts `ids` (sorted) and their lengths."""
    order = pd.Index(ids)
    pos = order.get_indexer(window["acct"].to_numpy())
    if (pos < 0).any():
        raise ValueError("Event for an account outside the period's samples")
    lengths = np.bincount(pos, minlength=len(order))
    if (lengths == 0).any():
        raise ValueError("A sample has no event in its window")
    slot = window.groupby("acct").cumcount().to_numpy()
    values = numeric_events(window)
    seq = np.zeros((len(order), MAX_EVENTS, values.shape[1]), dtype=np.float32)
    seq[pos, slot] = values
    return seq, lengths.astype(np.int64)


def token_frame(window, ids, sample_ids, labels, edges):
    tokens = event_tokens(window, edges)
    joined = tokens.groupby(window["acct"].to_numpy()).agg(" ".join).reindex(ids)
    strings = "[CLS] " + joined + " [SEP]"
    n_tokens = strings.str.count(" ") + 1
    if (n_tokens > MAX_LENGTH).any() or strings.isna().any():
        raise ValueError("A token sequence is missing or exceeds MAX_LENGTH")
    if not strings.str.contains(NOW_TOKEN, regex=False).all():
        raise ValueError("A sequence has no label-period event")
    return pd.DataFrame({"account_id": np.asarray(sample_ids, dtype=np.int64), "tokens": strings.to_numpy(),
                         "n_tokens": n_tokens.to_numpy(), "label": np.asarray(labels, dtype=np.int8)})


def aggregate_features(ev, prefix=""):
    """Own-activity aggregates of each account over the given events (counterparty counts included,
    counterparty identity not)."""
    a = ev["acct"].to_numpy()
    g = ev.groupby("acct")
    now = ev["now"].to_numpy() == 1
    inn = ev["direction_in"].to_numpy() == 1
    la = ev["log_amt"]

    def by(values):
        return pd.Series(values).groupby(a)

    out = pd.DataFrame({
        "n": g.size(), "n_in": g["direction_in"].sum(), "n_now": by(now).sum(), "n_now_in": by(now & inn).sum(),
        "ncp": g["cp"].nunique(), "new_cp_share": g["new_cp"].mean(), "new_cp_now": by(now & (ev["new_cp"] == 1)).sum(),
        "logamt_mean": g["log_amt"].mean(), "logamt_max": g["log_amt"].max(), "logamt_std": g["log_amt"].std().fillna(0),
        "cross_share": g["cross"].mean(), "ccy_share": g["ccy_diff"].mean(),
        "gap_median": g["gap"].median(), "gap_min": g["gap"].min(),
        "span_days": (g["ts"].max() - g["ts"].min()) / DAY,
    })
    for k, p in enumerate(PAY_NAMES):
        out[f"pay_{p}_share"] = by(ev["pay"].to_numpy() == k).mean()
    for side, mask in (("in", inn), ("out", ~inn)):
        s = ev[mask]
        out[f"ncp_{side}"] = s.groupby("acct")["cp"].nunique()
        out[f"logamt_{side}_sum"] = np.log1p(s.groupby("acct")["amount"].sum())
    hist = ~now
    has_hist = by(hist).sum() > 0
    for name, col in (("cross", ev["cross"]), ("logamt", la)):
        cur = col[now].groupby(a[now]).mean()
        old = col[hist].groupby(a[hist]).mean()
        out[f"{name}_change"] = (cur - old).reindex(out.index).where(has_hist.reindex(out.index), 0.0)
    out["has_history"] = has_hist.reindex(out.index).astype(np.int8)
    out = out.fillna(-1)
    out.columns = [prefix + c for c in out.columns]
    return out


HOP_STATS = ("n_out", "ncp_out", "n_in", "ncp_in")


def hop_features(w, active, num_accounts):
    """One hop: log activity statistics (over the whole window) of the accounts that pay each sample
    account and of the accounts it pays, mean and max over distinct counterparties."""
    src, dst = w["src"].to_numpy().astype(np.int64), w["dst"].to_numpy().astype(np.int64)
    pairs = np.unique(src * num_accounts + dst)
    ps, pd_ = pairs // num_accounts, pairs % num_accounts
    stats = np.column_stack([np.bincount(src, minlength=num_accounts), np.bincount(ps, minlength=num_accounts),
                             np.bincount(dst, minlength=num_accounts), np.bincount(pd_, minlength=num_accounts)])
    stats = np.log1p(stats.astype(np.float64))
    frames = []
    for side, me, other in (("in", pd_, ps), ("out", ps, pd_)):
        keep = np.isin(me, active)
        f = pd.DataFrame(stats[other[keep]], columns=HOP_STATS).groupby(me[keep]).agg(["mean", "max"])
        f.columns = [f"hop_{side}_{s}_{a}" for s, a in f.columns]
        frames.append(f)
    return pd.concat(frames, axis=1).reindex(active).fillna(0.0)


def edge_arrays(tx, period):
    """Every transaction, time-ordered, with the edge features the GNN reads (EDGE_FEATURE_NAMES)."""
    pays = np.eye(len(PAY_NAMES), dtype=np.float16)[tx["pay"].to_numpy()]
    attr = np.column_stack([np.log1p(tx["amount"].to_numpy()).astype(np.float16), pays,
                            tx["cross"].to_numpy(np.float16), tx["ccy_diff"].to_numpy(np.float16)])
    return {"src": tx["src"].to_numpy(np.int32), "dst": tx["dst"].to_numpy(np.int32),
            "timestamp": tx["ts"].to_numpy(np.int64), "period": np.asarray(period, dtype=np.int8),
            "edge_attr": attr, "edge_feature_names": np.asarray(EDGE_FEATURE_NAMES)}


def check_no_label_leak(frame_columns, vocab=VOCAB, feature_names=FEATURE_NAMES):
    """No model input may name or carry the typology."""
    names = [str(c).lower() for c in (*frame_columns, *vocab, *feature_names, *EDGE_FEATURE_NAMES)]
    hits = [n for n in names if any(f in n for f in FORBIDDEN)]
    if hits:
        raise ValueError(f"Typology reached a model input: {hits}")


# ── Build ────────────────────────────────────────────────────────────────────

def build(overwrite=False, data=DATA, out=OUT):
    data, out = Path(data), Path(out)
    if (out / "inputs.json").exists() and not overwrite:
        raise FileExistsError(f"{out / 'inputs.json'} exists; pass --overwrite to rebuild")
    start = time.time()
    index = json.loads((data / "index.json").read_text(encoding="utf-8"))
    for name, digest in index["sha256"].items():
        if sha256(data / name) != digest:
            raise RuntimeError(f"{name} changed since raw.py converted it")
    tx = pd.read_parquet(data / "transactions.parquet")
    tx["row"] = np.arange(len(tx), dtype=np.int64)
    bounds, period = period_bounds(tx["ts"].to_numpy())
    tx["period"] = period
    num_accounts = int(index["accounts"])
    typology_names = np.asarray(index["names"]["typology"])
    print(f"{len(tx):,} transactions; period boundaries {[str(pd.to_datetime(b, unit='s')) for b in bounds]}", flush=True)

    samples, windows, aggregates, typology = [], {}, [], []
    next_id = 0
    for k in range(1, N_PERIODS):
        lo, hi = window_rows(period, k)
        w = tx.iloc[lo:hi]
        active, label, recv, send = period_samples(w, k)
        ids = np.arange(next_id, next_id + len(active), dtype=np.int64)
        next_id += len(active)
        split = SPLIT_OF_PERIOD[k]
        samples.append(pd.DataFrame({"sample_id": ids, "account": active.astype(np.int32), "period": np.int8(k),
                                     "split": split, "label": label}))
        ev = events_table(w, active, k)
        window = last_events(ev)
        windows[k] = (window, active, ids, label)
        agg = aggregate_features(ev).join(aggregate_features(window, prefix="w30_"))
        agg = agg.join(hop_features(w, active, num_accounts)).reindex(active)
        if agg.isna().any().any():
            raise ValueError(f"period {k}: aggregates missing for some samples")
        agg.insert(0, "sample_id", ids)
        agg.insert(1, "split", split)
        agg.insert(2, "label", label)
        aggregates.append(agg.reset_index(drop=True))
        # analysis only: typology of each positive (most frequent in the period), role, earlier positives
        now = (w["period"].to_numpy() == k) & (w["label"].to_numpy() == 1)
        bad = w[now]
        ends = pd.concat([pd.DataFrame({"a": bad["src"].to_numpy(), "t": bad["typology"].to_numpy()}),
                          pd.DataFrame({"a": bad["dst"].to_numpy(), "t": bad["typology"].to_numpy()})])
        mode = ends.groupby("a")["t"].agg(lambda s: s.value_counts().index[0]).reindex(active)
        earlier = tx.iloc[:lo + int((w["period"].to_numpy() < k).sum())]
        earlier = earlier[earlier["label"] == 1]
        prior = np.isin(active, np.r_[earlier["src"].to_numpy(), earlier["dst"].to_numpy()])
        typology.append(pd.DataFrame({
            "sample_id": ids, "split": split, "label": label,
            "typology": np.where(mode.notna(), typology_names[mode.fillna(0).astype(int).to_numpy()], ""),
            "role_receiver": np.isin(active, recv).astype(np.int8), "role_sender": np.isin(active, send).astype(np.int8),
            "prior_positive": prior.astype(np.int8)}))
        print(f"  period {k} ({split}): {len(active):,} samples, {int(label.sum()):,} positive, "
              f"{len(ev):,} window events, mean sequence {min(len(window) / len(active), MAX_EVENTS):.1f} "
              f"({time.time() - start:.0f} s)", flush=True)
        del ev

    samples = pd.concat(samples, ignore_index=True)
    aggregates = pd.concat(aggregates, ignore_index=True)
    check_no_label_leak(aggregates.columns)
    train_events = pd.concat([windows[k][0] for k in SAMPLE_PERIODS["train"]])
    edges = fit_amount_edges(train_events)
    del train_events

    for sub in ("temporal", "semantic", "graph"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    scaler_rows = None
    for split in SPLITS:
        seqs, lens, labs, sids, frames = [], [], [], [], []
        for k in SAMPLE_PERIODS[split]:
            window, active, ids, label = windows[k]
            seq, lengths = sequences(window, active, ids)
            seqs.append(seq), lens.append(lengths), labs.append(label), sids.append(ids)
            frames.append(token_frame(window, active, ids, label, edges))
        seq, lengths = np.concatenate(seqs), np.concatenate(lens)
        np.savez_compressed(out / "temporal" / f"{split}_sequences.npz", sequences=seq, lengths=lengths,
                            labels=np.concatenate(labs).astype(np.float32), account_ids=np.concatenate(sids))
        if split == "train":
            valid = np.arange(MAX_EVENTS)[None, :] < lengths[:, None]
            scaler_rows = seq[valid]
        pd.concat(frames, ignore_index=True).to_parquet(out / "semantic" / f"{split}_tokenized.parquet", index=False)
        print(f"  {split}: sequences and tokens written ({time.time() - start:.0f} s)", flush=True)
        del seq, seqs

    mean, std = scaler_rows.mean(0), scaler_rows.std(0)
    binary = np.array([set(np.unique(scaler_rows[:, k])) <= {0.0, 1.0} for k in range(scaler_rows.shape[1])])
    std = np.where(binary | (std < 1e-8), 1.0, std)
    mean = np.where(binary, 0.0, mean)
    np.savez(out / "temporal" / "scaler.npz", mean=mean.astype(np.float32), std=std.astype(np.float32), binary=binary)
    atomic_json(out / "temporal" / "feature_names.json", {"dataset": "saml_d", "feature_names": FEATURE_NAMES,
                                                          "max_transactions": MAX_EVENTS})
    atomic_json(out / "semantic" / "tokenizer_config.json", {
        "vocab": list(VOCAB), "vocab_size": len(VOCAB), "tokens_per_txn": TOKENS_PER_EVENT,
        "max_length": MAX_LENGTH, "amount_thresholds": edges, "amount_quantiles": list(AMOUNT_QUANTILES),
        "gap_edges_seconds": list(GAP_EDGES), "now_token": NOW_TOKEN,
        "fitted_on": "train samples' last-30 events (periods 1-2)"})
    samples.to_parquet(out / "samples.parquet", index=False)
    aggregates.to_parquet(out / "aggregates.parquet", index=False)
    pd.concat(typology, ignore_index=True).to_parquet(out / "typology.parquet", index=False)
    np.savez_compressed(out / "graph" / "edges.npz", **edge_arrays(tx, period))

    counts = samples.groupby("split")["label"].agg(["size", "sum"])
    atomic_json(out / "split_config.json", {
        "dataset": "SAML-D (Oztas et al. 2023)", "registration": "docs/SAML_D_THREE_VIEW.md",
        "periods": f"{N_PERIODS} periods of equal transaction count; a row at a boundary second goes to the later one",
        "boundaries_unix": [int(b) for b in bounds], "boundaries_utc": [str(pd.to_datetime(b, unit="s")) for b in bounds],
        "sample_periods": {s: list(p) for s, p in SAMPLE_PERIODS.items()},
        "window": "the sample's period and the one before it",
        "unit": "an account with a transaction in the period; positive if it sends or receives laundering in it",
        "num_accounts": num_accounts,
        "counts": {s: {"samples": int(counts.loc[s, "size"]), "positives": int(counts.loc[s, "sum"])} for s in SPLITS},
        "max_events": MAX_EVENTS, "index_sha256": index["sha256"]})
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "inputs.json")
    atomic_json(out / "inputs.json", {"files": {p.relative_to(out).as_posix(): sha256(p) for p in files},
                                      "code_sha256": sha256(Path(__file__))})
    print(f"done: {len(files)} files ({time.time() - start:.0f} s)")


def verify(out=OUT):
    record = json.loads((Path(out) / "inputs.json").read_text(encoding="utf-8"))
    bad = [f for f, d in record["files"].items() if sha256(Path(out) / f) != d]
    if bad:
        raise RuntimeError(f"Inputs changed since build: {bad}")
    print(f"{len(record['files'])} input files match inputs.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "verify"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    build(args.overwrite) if args.command == "build" else verify()


if __name__ == "__main__":
    main()
