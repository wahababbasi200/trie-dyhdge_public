"""
inputs.py
---------
Experiment inputs for the B4E three-view study, registered in docs/ETH_PHISH_THREE_VIEW.md.

Built from the integer tables of prepare.py:

    population   BERT4ETH's account rule applied to both classes (fit.population):
                 3,220 phishers and 589,185 normal accounts
    split        60/20/20 of accounts by first activity. Each account's history is cut at
                 its split's boundary: train at B1, validation at B2, test at the last block
    aggregates   account features over the full history before the cut (tree baselines),
                 plus the same features over the last 30 events (matched-information tree)
    temporal     the last 30 events before the cut as numeric vectors (BiLSTM)
    semantic     the SAME 30 events as domain tokens (BERT): S and T read identical events,
                 so S - T measures the representation, not extra information
    graph        every transaction as a directed edge with features, sorted by time; a
                 snapshot for a split keeps the edges at or before its cut

Outputs under data/processed/eth_phish/v1/ (refuses to overwrite unless --overwrite):
    split_config.json, accounts.parquet, aggregates.parquet,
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

from src.eth_phish.fit import first_activity_split, population  # noqa: E402
from src.provenance import atomic_json, sha256  # noqa: E402

DATA = ROOT / "data" / "processed" / "eth_phish"
OUT = DATA / "v1"
SPLITS = ("train", "val", "test")
TRAIN_FRAC, VAL_FRAC = 0.60, 0.20
MAX_EVENTS = 30
AMOUNT_QUANTILES = (0.20, 0.50, 0.80, 0.95)
DAY = 86400

# Call types from the 4-byte method id. Unlisted ids, including malformed short inputs, are OTHER.
CALLS = ("PLAIN", "TOKEN", "APPROVE", "SWAP", "WRAP", "OTHER")
CALL_OF_METHOD = {
    "0x": "PLAIN",
    "0xa9059cbb": "TOKEN", "0x23b872dd": "TOKEN",                         # transfer, transferFrom
    "0x095ea7b3": "APPROVE", "0xa22cb465": "APPROVE",                     # approve, setApprovalForAll
    "0x7ff36ab5": "SWAP", "0x18cbafe5": "SWAP", "0x38ed1739": "SWAP",     # Uniswap V2 router
    "0xfb3bdb41": "SWAP", "0x791ac947": "SWAP", "0x8803dbee": "SWAP",
    "0x5ae401dc": "SWAP", "0xac9650d8": "SWAP", "0x414bf389": "SWAP",     # V3 multicall / exactInputSingle
    "0xd0e30db0": "WRAP", "0x2e1a7d4d": "WRAP",                           # WETH deposit, withdraw
}
GAP_EDGES = (60, 3600, DAY, 7 * DAY)          # < 1 min, < 1 h, < 1 day, < 1 week, longer
GAP_TOKENS = ("GAP_FIRST", "GAP_MINUTE", "GAP_HOUR", "GAP_DAY", "GAP_WEEK", "GAP_LONG")
AMOUNT_TOKENS = ("AMT_ZERO", "AMT_VERY_LOW", "AMT_LOW", "AMT_MEDIUM", "AMT_HIGH", "AMT_VERY_HIGH")
TIME_TOKENS = ("TIME_LATE_NIGHT", "TIME_MORNING", "TIME_AFTERNOON", "TIME_EVENING")
SPECIALS = ("[CLS]", "[SEP]", "[PAD]", "[MASK]", "[TXN]")
VOCAB = (SPECIALS + ("DIR_IN", "DIR_OUT") + AMOUNT_TOKENS + tuple(f"CALL_{c}" for c in CALLS)
         + TIME_TOKENS + ("DAY_WEEKDAY", "DAY_WEEKEND") + GAP_TOKENS)
TOKENS_PER_EVENT = 7
MAX_LENGTH = 216                               # 2 + 7 * 30 = 212, rounded up to a multiple of 8
FEATURE_NAMES = (["direction_in", "log_value", "zero_value"] + [f"call_{c.lower()}" for c in CALLS]
                 + ["time_of_day", "day_of_week", "log_gap", "is_first"])


# ── Population, split and cuts ───────────────────────────────────────────────

def accounts_table(labelled, tx):
    pop = population(labelled, tx)
    split, b1, b2 = first_activity_split(pop, TRAIN_FRAC, VAL_FRAC)
    end = int(tx["timestamp"].max())
    cuts = {"train": b1, "val": b2, "test": end}
    table = pd.DataFrame({"label": pop["label"].astype(np.int8), "split": split,
                          "first": pop["first"].astype(np.int64)})
    table["cut"] = table["split"].map(cuts).astype(np.int64)
    if (table["first"] > table["cut"]).any():
        raise ValueError("An account starts after its own cut")
    return table, cuts


def call_codes(method_names, other_code):
    """Method code (prepare.py) -> index into CALLS."""
    lookup = np.full(other_code + 1, CALLS.index("OTHER"), dtype=np.int8)
    for code, name in enumerate(method_names):
        lookup[code] = CALLS.index(CALL_OF_METHOD.get(name, "OTHER"))
    return lookup


def events_table(tx, accounts, call_lookup):
    """One row per (account, transaction) before the account's cut, both directions, time-ordered.
    A self-transfer is one OUT event."""
    keep = ["src", "dst", "timestamp", "block_number", "tx_index", "value_eth", "method"]
    ids = accounts.index.to_numpy()
    out = tx.loc[tx["src"].isin(ids), keep].assign(acct=lambda d: d["src"], cp=lambda d: d["dst"], direction_in=0)
    inn = tx.loc[tx["dst"].isin(ids) & (tx["dst"] != tx["src"]), keep].assign(
        acct=lambda d: d["dst"], cp=lambda d: d["src"], direction_in=1)
    ev = pd.concat([out, inn], ignore_index=True).drop(columns=["src", "dst"])
    ev["cut"] = accounts["cut"].reindex(ev["acct"].to_numpy()).to_numpy()
    ev = ev[ev["timestamp"] <= ev["cut"]].drop(columns="cut")
    ev = ev.sort_values(["acct", "timestamp", "block_number", "tx_index", "direction_in"], kind="stable")
    ev = ev.reset_index(drop=True)
    ev["call"] = call_lookup[ev["method"].to_numpy()]
    ev["gap"] = ev.groupby("acct")["timestamp"].diff()
    stamp = pd.to_datetime(ev["timestamp"], unit="s")
    ev["hour"] = stamp.dt.hour.astype(np.int8)
    ev["weekday"] = stamp.dt.weekday.astype(np.int8)
    ev["minute_of_day"] = (stamp.dt.hour * 60 + stamp.dt.minute).astype(np.int16)
    return ev


def last_events(ev, n=MAX_EVENTS):
    """The most recent n events of each account, still oldest first."""
    rank = ev.groupby("acct").cumcount(ascending=False)
    return ev[rank < n].reset_index(drop=True)


# ── Views ────────────────────────────────────────────────────────────────────

def fit_amount_edges(train_events):
    nonzero = train_events.loc[train_events["value_eth"] > 0, "value_eth"]
    return [float(nonzero.quantile(q)) for q in AMOUNT_QUANTILES]


def amount_bin(value, edges):
    """0 = zero value; 1..5 = quantile bins of the non-zero train values."""
    value = np.asarray(value)
    return np.where(value == 0, 0, 1 + np.searchsorted(np.asarray(edges), value, side="right")).astype(np.int8)


def gap_bin(gap):
    gap = np.asarray(gap, dtype=np.float64)
    out = 1 + np.searchsorted(np.asarray(GAP_EDGES, dtype=np.float64), np.nan_to_num(gap), side="right")
    return np.where(np.isnan(gap), 0, out).astype(np.int8)


def numeric_events(ev):
    """Per event, the FEATURE_NAMES vector."""
    calls = np.eye(len(CALLS), dtype=np.float32)[ev["call"].to_numpy()]
    first = ev["gap"].isna().to_numpy()
    return np.column_stack([
        ev["direction_in"].to_numpy(np.float32),
        np.log1p(ev["value_eth"].to_numpy()).astype(np.float32),
        (ev["value_eth"].to_numpy() == 0).astype(np.float32),
        calls,
        (ev["minute_of_day"].to_numpy() / 1440.0).astype(np.float32),
        (ev["weekday"].to_numpy() / 6.0).astype(np.float32),
        np.log1p(ev["gap"].fillna(0).to_numpy()).astype(np.float32),
        first.astype(np.float32),
    ])


def event_tokens(ev, edges):
    """Per event, its 7 tokens as one string."""
    direction = np.where(ev["direction_in"].to_numpy() == 1, "DIR_IN", "DIR_OUT")
    amount = np.asarray(AMOUNT_TOKENS)[amount_bin(ev["value_eth"].to_numpy(), edges)]
    call = np.asarray([f"CALL_{c}" for c in CALLS])[ev["call"].to_numpy()]
    clock = np.asarray(TIME_TOKENS)[ev["hour"].to_numpy() // 6]
    day = np.where(ev["weekday"].to_numpy() >= 5, "DAY_WEEKEND", "DAY_WEEKDAY")
    gap = np.asarray(GAP_TOKENS)[gap_bin(ev["gap"].to_numpy())]
    parts = [np.full(len(ev), "[TXN]"), direction, amount, call, clock, day, gap]
    return pd.Series([" ".join(p) for p in zip(*parts)], index=ev.index)


def sequences(window, ids, labels):
    """Padded (n, MAX_EVENTS, d) numeric sequences and the token strings for the same events."""
    order = pd.Index(ids)
    pos = order.get_indexer(window["acct"].to_numpy())
    if (pos < 0).any():
        raise ValueError("Event for an account outside the split")
    lengths = np.bincount(pos, minlength=len(order))
    if (lengths == 0).any():
        raise ValueError("An account has no event before its cut")
    slot = window.groupby("acct").cumcount().to_numpy()      # window is time-ordered per account
    values = numeric_events(window)
    seq = np.zeros((len(order), MAX_EVENTS, values.shape[1]), dtype=np.float32)
    seq[pos, slot] = values
    return seq, lengths.astype(np.int64), np.asarray(labels, dtype=np.float32)


def token_frame(window, ids, labels, edges):
    tokens = event_tokens(window, edges)
    joined = tokens.groupby(window["acct"].to_numpy()).agg(" ".join).reindex(ids)
    strings = "[CLS] " + joined + " [SEP]"
    n_tokens = strings.str.count(" ") + 1
    if (n_tokens > MAX_LENGTH).any():
        raise ValueError("A token sequence exceeds MAX_LENGTH")
    return pd.DataFrame({"account_id": np.asarray(ids, dtype=np.int64), "tokens": strings.to_numpy(),
                         "n_tokens": n_tokens.to_numpy(), "label": np.asarray(labels, dtype=np.int8)})


def aggregate_features(ev, degree_at_cut, prefix=""):
    """Account aggregates over the given events. `degree_at_cut` gives each counterparty's degree
    in the account's snapshot (an array per split, chosen by the caller)."""
    g = ev.groupby("acct")
    v = np.log1p(ev["value_eth"])
    out = pd.DataFrame({
        "n": g.size(), "n_in": g["direction_in"].sum(), "ncp": g["cp"].nunique(),
        "logv_mean": v.groupby(ev["acct"]).mean(), "logv_max": v.groupby(ev["acct"]).max(),
        "zero_share": (ev["value_eth"] == 0).groupby(ev["acct"]).mean(),
        "gap_median": g["gap"].median(), "gap_min": g["gap"].min(),
        "life_days": (g["timestamp"].max() - g["timestamp"].min()) / DAY,
        "night_share": (ev["hour"] < 6).groupby(ev["acct"]).mean(),
        "weekend_share": (ev["weekday"] >= 5).groupby(ev["acct"]).mean(),
    })
    for k, c in enumerate(CALLS):
        out[f"call_{c.lower()}_share"] = (ev["call"] == k).groupby(ev["acct"]).mean()
    for side, flag in (("in", 1), ("out", 0)):
        s = ev[ev["direction_in"] == flag]
        out[f"ncp_{side}"] = s.groupby("acct")["cp"].nunique()
        out[f"logv_{side}_sum"] = np.log1p(s.groupby("acct")["value_eth"].sum())
    deg = np.log1p(degree_at_cut)
    out["cp_logdeg_mean"] = deg.groupby(ev["acct"]).mean()
    out["cp_logdeg_max"] = deg.groupby(ev["acct"]).max()
    out["cp_deg1_share"] = (degree_at_cut == 1).groupby(ev["acct"]).mean()
    out = out.fillna(-1)
    out.columns = [prefix + c for c in out.columns]
    return out


def counterparty_degree(events, deg):
    """Each event's counterparty degree in the snapshot; 0 for a contract creation (no receiver)."""
    cp = events["cp"].to_numpy()
    return pd.Series(np.where(cp >= 0, deg[np.clip(cp, 0, None)], 0), index=events.index)


def degrees(tx, cut):
    upto = tx["timestamp"].to_numpy() <= cut
    n = int(max(tx["src"].max(), tx["dst"].max())) + 1
    dst = tx["dst"].to_numpy()[upto]
    return np.bincount(np.r_[tx["src"].to_numpy()[upto], dst[dst >= 0]], minlength=n)


def edge_arrays(tx, call_lookup):
    """Every transaction with a receiver, time-sorted, with the edge features the GNN reads."""
    e = tx[tx["dst"] >= 0]
    stamp = pd.to_datetime(e["timestamp"], unit="s")
    calls = np.eye(len(CALLS), dtype=np.float16)[call_lookup[e["method"].to_numpy()]]
    attr = np.column_stack([
        np.log1p(e["value_eth"].to_numpy()).astype(np.float16),
        (e["value_eth"].to_numpy() == 0).astype(np.float16),
        calls,
        ((stamp.dt.hour * 60 + stamp.dt.minute).to_numpy() / 1440.0).astype(np.float16),
        (stamp.dt.weekday.to_numpy() / 6.0).astype(np.float16),
    ])
    return {"src": e["src"].to_numpy(np.int32), "dst": e["dst"].to_numpy(np.int32),
            "timestamp": e["timestamp"].to_numpy(np.int64), "edge_attr": attr,
            "edge_feature_names": np.asarray(["log_value", "zero_value"] + [f"call_{c.lower()}" for c in CALLS]
                                             + ["time_of_day", "day_of_week"])}


# ── Build ────────────────────────────────────────────────────────────────────

def build(overwrite=False):
    if (OUT / "inputs.json").exists() and not overwrite:
        raise FileExistsError(f"{OUT / 'inputs.json'} exists; pass --overwrite to rebuild")
    start = time.time()
    index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    for name, digest in index["sha256"].items():
        if sha256(DATA / name) != digest:
            raise RuntimeError(f"{name} changed since prepare.py indexed it")
    tx = pd.read_parquet(DATA / "transactions.parquet")
    labelled = pd.read_parquet(DATA / "labelled.parquet").set_index("id")
    methods = json.loads((DATA / "method_ids.json").read_text(encoding="utf-8"))
    lookup = call_codes(methods["names"], methods["other_code"])

    accounts, cuts = accounts_table(labelled, tx)
    print(f"population {len(accounts):,} ({int(accounts.label.sum()):,} phishers); cuts "
          f"{ {k: str(pd.to_datetime(v, unit='s')) for k, v in cuts.items()} } ({time.time() - start:.0f} s)", flush=True)
    ev = events_table(tx, accounts, lookup)
    window = last_events(ev)
    print(f"{len(ev):,} events before the cuts; {len(window):,} in the last-30 windows ({time.time() - start:.0f} s)", flush=True)
    edges = fit_amount_edges(window[window["acct"].isin(accounts.index[accounts.split == "train"])])

    for sub in ("temporal", "semantic", "graph"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    aggregates = []
    scaler_rows = None
    for split in SPLITS:
        members = accounts[accounts["split"] == split]
        ids, labels = members.index.to_numpy(), members["label"].to_numpy()
        w = window[window["acct"].isin(ids)]
        seq, lengths, lab = sequences(w, ids, labels)
        np.savez_compressed(OUT / "temporal" / f"{split}_sequences.npz", sequences=seq, lengths=lengths, labels=lab,
                 account_ids=ids.astype(np.int64))
        if split == "train":
            valid = np.arange(MAX_EVENTS)[None, :] < lengths[:, None]
            scaler_rows = seq[valid]
        token_frame(w, ids, labels, edges).to_parquet(OUT / "semantic" / f"{split}_tokenized.parquet", index=False)
        deg = degrees(tx, cuts[split])
        full = ev[ev["acct"].isin(ids)]
        cp_deg_full = counterparty_degree(full, deg)
        cp_deg_win = counterparty_degree(w, deg)
        agg = aggregate_features(full, cp_deg_full).join(aggregate_features(w, cp_deg_win, prefix="w30_"))
        agg = agg.reindex(ids)
        if agg.isna().any().any():
            raise ValueError(f"{split}: aggregates missing for some accounts")
        agg.insert(0, "split", split)
        agg.insert(1, "label", labels)
        aggregates.append(agg)
        print(f"  {split}: {len(ids):,} accounts, {int(labels.sum())} phishers, mean events "
              f"{lengths.mean():.1f} ({time.time() - start:.0f} s)", flush=True)

    mean, std = scaler_rows.mean(0), scaler_rows.std(0)
    binary = np.array([set(np.unique(scaler_rows[:, k])) <= {0.0, 1.0} for k in range(scaler_rows.shape[1])])
    std = np.where(binary | (std < 1e-8), 1.0, std)
    mean = np.where(binary, 0.0, mean)
    np.savez(OUT / "temporal" / "scaler.npz", mean=mean.astype(np.float32), std=std.astype(np.float32), binary=binary)
    atomic_json(OUT / "temporal" / "feature_names.json", {"dataset": "eth_phish", "feature_names": FEATURE_NAMES,
                                                          "max_transactions": MAX_EVENTS})
    atomic_json(OUT / "semantic" / "tokenizer_config.json", {
        "vocab": list(VOCAB), "vocab_size": len(VOCAB), "tokens_per_txn": TOKENS_PER_EVENT,
        "max_length": MAX_LENGTH, "amount_thresholds": edges, "amount_quantiles": list(AMOUNT_QUANTILES),
        "gap_edges_seconds": list(GAP_EDGES), "call_of_method": CALL_OF_METHOD,
        "fitted_on": "train split's last-30 events, non-zero values"})
    pd.concat(aggregates).rename_axis("account_id").reset_index().to_parquet(OUT / "aggregates.parquet", index=False)
    accounts.rename_axis("account_id").reset_index().to_parquet(OUT / "accounts.parquet", index=False)
    np.savez_compressed(OUT / "graph" / "edges.npz", **edge_arrays(tx, lookup))

    counts = accounts.groupby("split")["label"].agg(["size", "sum"])
    atomic_json(OUT / "split_config.json", {
        "dataset": "eth_phish (B4E, BERT4ETH)", "registration": "docs/ETH_PHISH_THREE_VIEW.md",
        "population": "3 <= rows in own files <= 10,000 and >= 1 transaction sent (both classes)",
        "split": f"{TRAIN_FRAC:.0%}/{VAL_FRAC:.0%}/{1 - TRAIN_FRAC - VAL_FRAC:.0%} of accounts by first activity",
        "cuts_unix": cuts, "cuts_utc": {k: str(pd.to_datetime(v, unit="s")) for k, v in cuts.items()},
        "counts": {s: {"accounts": int(counts.loc[s, "size"]), "phishers": int(counts.loc[s, "sum"])} for s in SPLITS},
        "max_events": MAX_EVENTS, "index_sha256": index["sha256"]})
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "inputs.json")
    atomic_json(OUT / "inputs.json", {"files": {p.relative_to(OUT).as_posix(): sha256(p) for p in files},
                                      "code_sha256": sha256(Path(__file__))})
    print(f"done: {len(files)} files ({time.time() - start:.0f} s)")


def verify():
    record = json.loads((OUT / "inputs.json").read_text(encoding="utf-8"))
    bad = [f for f, d in record["files"].items() if sha256(OUT / f) != d]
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
