"""
preprocessing.py
----------------
Build the canonical IBM-AML HI-Small split: the window-instance design decided
on 2026-09-19 (`docs/IBM_AML_EDA_2026-09-19.md` §5).

Why this differs from PaySim
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
PaySim sorts accounts by last transaction and cuts 70/15/15. That is sound only
when accounts are ephemeral, which PaySim's were: 99.5% of fraud receivers were
single-use mules, so last-activity was effectively a random draw.

IBM-AML accounts persist (96.6% transact more than once) and fraud receivers
have median degree 24 against 6 overall. An account with k transactions draws k
timestamps, so its maximum sorts later — last-activity rank correlates +0.749
with log degree, and the PaySim-style split lands a 4.06x fraud-rate shift on
test (0.483% -> 1.961%) with median degree rising 3 -> 42. PR-AUC's baseline is
the base rate, so those test scores would be inflated by the split itself.

The window-instance design instead cuts TIME, not accounts:

    train   accounts receiving in [start, T1]     label: laundering in window
    val     accounts receiving in (T1, T2]        label: laundering in window
    test    accounts receiving in (T2, end]       label: laundering in window

with T1/T2 at the 70%/85% quantiles of transaction volume. Measured base rates
0.453% / 0.269% / 0.338% and median degree 5 / 4 / 3 — comparable across splits,
no degree confound.

Population: accounts that RECEIVE at least one transaction in the window, since
the label is receiver-side (a pure sender cannot be positive). This mirrors
PaySim, whose account universe was its receiver accounts.

Accounts recur across windows — that is the design, not a bug. The label is
per-window, not per-account, and account identity is never a feature.

Outputs (never overwritten silently; pass --overwrite):
    data/processed/ibm_aml/{train,val,test}_accounts.parquet
    data/processed/ibm_aml/split_config.json

Usage:
    python -m src.ibm_aml.preprocessing
    python -m src.ibm_aml.preprocessing --train-frac 0.70 --val-frac 0.15
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_TRANS = PROJECT_ROOT / "data" / "ibm_aml" / "HI-Small_Trans.csv"
RAW_ACCOUNTS = PROJECT_ROOT / "data" / "ibm_aml" / "HI-Small_accounts.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ibm_aml"

SPLITS = ("train", "val", "test")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_transactions(path: Path | None = None) -> pd.DataFrame:
    """Raw HI-Small transactions with composite account keys and a minute index.

    Accounts are unique only as (bank, account); the CSV has two columns
    literally named 'Account', which pandas reads as 'Account'/'Account.1'.
    """
    path = RAW_TRANS if path is None else Path(path)
    df = pd.read_csv(
        path,
        dtype={"From Bank": str, "Account": str, "To Bank": str, "Account.1": str,
               "Receiving Currency": "category", "Payment Currency": "category",
               "Payment Format": "category", "Is Laundering": np.int8},
        parse_dates=["Timestamp"],
    )
    df.columns = ["ts", "from_bank", "from_acct", "to_bank", "to_acct",
                  "amt_recv", "curr_recv", "amt_paid", "curr_paid", "fmt", "is_laundering"]
    df["src"] = df["from_bank"].astype(str) + "_" + df["from_acct"].astype(str)
    df["dst"] = df["to_bank"].astype(str) + "_" + df["to_acct"].astype(str)
    # Integer minutes since the first transaction: the graph builder's `t`.
    df["t"] = ((df["ts"] - df["ts"].min()).dt.total_seconds() // 60).astype(np.int64)
    return df


def add_reference_amounts(df: pd.DataFrame, train_boundary: int,
                          min_observations: int | None = None) -> pd.DataFrame:
    """Attach `amt_usd`, converted with rates fitted on the train window only.

    Every consumer of amounts -- tokens, sequences, graph features and the
    canonical aggregates -- works in one currency. See src/ibm_aml/fx.py.
    """
    from src.ibm_aml import fx

    train = df[df["t"] <= train_boundary]
    cross = train[train["curr_paid"].astype(str) != train["curr_recv"].astype(str)]
    currencies = set(df["curr_paid"].astype(str)) | set(df["curr_recv"].astype(str))
    if cross.empty and len(currencies) == 1:
        # Identity is only safe when there is genuinely ONE currency. The
        # earlier version fired on "no conversion rows", which is also true
        # when USD->USD, EUR->EUR and JPY->JPY coexist without any conversion
        # between them -- and then silently declared a yen worth a dollar.
        rates = {c: 1.0 for c in currencies}
        logger.info("Single currency (%s); no conversion needed",
                    next(iter(currencies)))
    elif cross.empty:
        raise ValueError(
            f"{len(currencies)} currencies present ({sorted(currencies)}) but no "
            "cross-currency transactions in the train window, so no exchange "
            "rate can be derived. Supply rates explicitly rather than assuming "
            "every currency has equal value.")
    elif min_observations is None:
        rates = fx.derive_rates(train)
    else:
        rates = fx.derive_rates(train, min_observations=min_observations)
    df = df.copy()
    df["amt_usd"] = fx.to_reference(df, rates)
    return df, rates


def window_boundaries(df: pd.DataFrame, train_frac: float = 0.70,
                      val_frac: float = 0.15) -> Dict[str, int]:
    """Window ends at transaction-volume quantiles, in the `t` minute index.

    Volume rather than wall-clock, because HI-Small is extremely front-loaded:
    99.978% of transactions land before 2022-09-11 and the last eight days are
    a negligible tail. The tail folds into the test window; it cannot carry a
    boundary of its own.
    """
    if not 0 < train_frac < train_frac + val_frac < 1:
        raise ValueError(f"Bad fractions: train={train_frac}, val={val_frac}")
    order = np.sort(df["t"].to_numpy())
    t1 = int(order[int(train_frac * len(order))])
    t2 = int(order[int((train_frac + val_frac) * len(order))])
    end = int(order[-1])
    if not t1 < t2 < end:
        raise ValueError(f"Degenerate boundaries: t1={t1}, t2={t2}, end={end}")
    return {"train": t1, "val": t2, "test": end}


def _window_mask(df: pd.DataFrame, split: str, bounds: Dict[str, int]) -> pd.Series:
    """Rows inside a split's own window (not the cumulative graph window)."""
    if split == "train":
        return df["t"] <= bounds["train"]
    if split == "val":
        return (df["t"] > bounds["train"]) & (df["t"] <= bounds["val"])
    return df["t"] > bounds["val"]


def build_split_table(df: pd.DataFrame, split: str,
                      bounds: Dict[str, int]) -> pd.DataFrame:
    """One window's account instances, with in-window aggregate features.

    Rows are accounts that receive at least one transaction in the window,
    sorted by account_id so the ordering is deterministic and independent of
    input row order — the fix for the tie-instability that broke the PaySim
    split on 2026-08-28.
    """
    window = df[_window_mask(df, split, bounds)]
    if window.empty:
        raise ValueError(f"Window '{split}' contains no transactions.")

    # Volumes are summed in the REFERENCE CURRENCY. Summing raw amt_paid adds
    # yen to bitcoin, and segmentation derives mean_amount from these totals,
    # so the segment token partly encoded currency denomination. Converting
    # here changed ~9% of segment assignments.
    if "amt_usd" not in window.columns:
        raise ValueError(
            "Expected an 'amt_usd' column; convert amounts with src/ibm_aml/fx.py "
            "before building the canonical split.")

    incoming = window.groupby("dst", observed=True).agg(
        in_txn_count=("amt_usd", "size"),
        in_volume=("amt_usd", "sum"),
        in_unique_senders=("src", "nunique"),
        first_t=("t", "min"),
        last_t=("t", "max"),
        is_fraud_receiver=("is_laundering", "max"),
    )
    outgoing = window.groupby("src", observed=True).agg(
        out_txn_count=("amt_usd", "size"),
        out_volume=("amt_usd", "sum"),
        out_unique_receivers=("dst", "nunique"),
        out_first_t=("t", "min"),
        out_last_t=("t", "max"),
    )
    # A self-transaction appears on both sides but is ONE event. Counting it
    # twice contradicts the distinct-event meaning used by the sequence
    # builders and by every activity feature; 79,360 train accounts whose only
    # in-window event is a self-transaction were being credited with two.
    self_counts = (window[window["src"] == window["dst"]]
                   .groupby("dst", observed=True).size())

    table = incoming.join(outgoing, how="left")
    for col in ("out_txn_count", "out_volume", "out_unique_receivers"):
        table[col] = table[col].fillna(0.0)
    # Activity span covers both directions for accounts that also send.
    table["first_t"] = table[["first_t", "out_first_t"]].min(axis=1).astype(np.int64)
    table["last_t"] = table[["last_t", "out_last_t"]].max(axis=1).astype(np.int64)
    table = table.drop(columns=["out_first_t", "out_last_t"])

    table["self_txn_count"] = self_counts.reindex(table.index).fillna(0).astype(np.int64)
    # Distinct events: in + out, minus the self-transactions counted on both sides.
    table["txn_count"] = (table["in_txn_count"] + table["out_txn_count"]
                          - table["self_txn_count"])
    self_volume = (window[window["src"] == window["dst"]]
                   .groupby("dst", observed=True)["amt_usd"].sum())
    table["total_volume"] = (table["in_volume"] + table["out_volume"]
                             - self_volume.reindex(table.index).fillna(0.0))
    table["active_duration"] = table["last_t"] - table["first_t"]
    table["is_fraud_receiver"] = table["is_fraud_receiver"].astype(np.int8)
    # Every instance in a window shares the window end; split_boundaries()
    # reads this instead of guessing from per-account activity.
    table["window_start"] = np.int64(0 if split == "train"
                                    else bounds["train"] if split == "val"
                                    else bounds["val"])
    table["window_end"] = np.int64(bounds[split])

    table.index.name = "account_id"
    return table.sort_index(kind="stable")


def build(train_frac: float = 0.70, val_frac: float = 0.15,
         output_dir: Path | None = None, overwrite: bool = False,
         trans_path: Path | None = None,
         fx_min_observations: int | None = None) -> Dict[str, pd.DataFrame]:
    output_dir = OUTPUT_DIR if output_dir is None else Path(output_dir)
    existing = [output_dir / f"{s}_accounts.parquet" for s in SPLITS]
    if any(p.exists() for p in existing) and not overwrite:
        raise FileExistsError(
            f"Canonical split already exists in {output_dir}. Pass --overwrite "
            "only if you intend to replace it — downstream encoders, embeddings "
            "and graph snapshots are all keyed to these files.")

    logger.info("Loading %s", trans_path or RAW_TRANS)
    df = load_transactions(trans_path)
    logger.info("  %d transactions, %d laundering (%.4f%%)",
                len(df), df["is_laundering"].sum(), 100 * df["is_laundering"].mean())

    bounds = window_boundaries(df, train_frac, val_frac)
    t0 = df["ts"].min()
    logger.info("Window ends (minutes since %s): %s", t0, bounds)

    # Convert before aggregating: volumes summed across 15 currencies are not
    # a quantity, and segmentation reads them.
    df, rates = add_reference_amounts(df, bounds["train"], fx_min_observations)
    logger.info("FX rates fitted on the train window for %d currencies", len(rates))

    tables = {s: build_split_table(df, s, bounds) for s in SPLITS}

    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": "ibm_aml_hi_small",
        "design": "window_instance",
        "design_doc": "docs/IBM_AML_EDA_2026-09-19.md",
        "train_frac": train_frac,
        "val_frac": val_frac,
        "t_origin": str(t0),
        "t_unit": "minutes_since_t_origin",
        "window_ends_t": bounds,
        "window_ends_ts": {
            s: str(t0 + pd.Timedelta(minutes=int(b))) for s, b in bounds.items()},
        "fx_reference": "US Dollar",
        "fx_rates": dict(sorted(rates.items())),
        "amount_units": "reference currency (amt_usd); volumes and mean amounts converted",
        "txn_count_semantics": "distinct events (in + out - self, a self-transaction is one event)",
        "label": "received >=1 laundering transaction within the split's own window",
        "population": "accounts receiving >=1 transaction within the window",
        "splits": {},
    }
    for split, table in tables.items():
        path = output_dir / f"{split}_accounts.parquet"
        table.to_parquet(path)
        pos = int(table["is_fraud_receiver"].sum())
        config["splits"][split] = {
            "n_accounts": int(len(table)),
            "n_positive": pos,
            "positive_rate": float(pos / len(table)),
            "median_txn_count": float(table["txn_count"].median()),
            "window_end_t": int(bounds[split]),
            "file_sha256": sha256(path),
        }
        logger.info("  %-5s %8d accounts  %5d positive (%.3f%%)  median txns %.0f -> %s",
                    split, len(table), pos, 100 * pos / len(table),
                    table["txn_count"].median(), path.name)

    for path in (RAW_TRANS if trans_path is None else Path(trans_path), RAW_ACCOUNTS):
        if path.exists():
            config.setdefault("source_files", {})[path.name] = {
                "bytes": path.stat().st_size, "sha256": sha256(path)}

    (output_dir / "split_config.json").write_text(json.dumps(config, indent=2))
    logger.info("Split config -> %s", output_dir / "split_config.json")
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--trans-path", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    build(args.train_frac, args.val_frac, args.output_dir, args.overwrite,
          args.trans_path)


if __name__ == "__main__":
    main()
