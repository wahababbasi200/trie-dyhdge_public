"""
raw.py
------
Convert SAML-D (Oztas et al., IEEE ICEBE 2023; Kaggle
berkanoztas/synthetic-transaction-monitoring-dataset-aml, CC BY-NC-SA 4.0) from its CSV to an
integer table for the three-view study registered in docs/SAML_D_THREE_VIEW.md.

Input:  data/SAML-D.csv (9,504,852 rows, 12 columns; git-ignored)
Output: data/processed/saml_d/
    transactions.parquet   one row per transaction, in file order (already time-ordered):
                           ts (unix s), src, dst (account index), amount, pay (payment type code),
                           cross (sender and receiver bank locations differ), ccy_diff (payment and
                           received currencies differ), the four location/currency codes, label,
                           typology (code)
    account_ids.npy        raw account number of each account index
    index.json             category names, row counts and the sha256 of every file

`typology` (the CSV's Laundering_type) names the label: its values are disjoint between the
classes. It is kept here only so the analysis can break recall down by typology; inputs.py never
writes it into a model input.

Commands:
    convert [--overwrite]
    verify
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

CSV = ROOT / "data" / "SAML-D.csv"
OUT = ROOT / "data" / "processed" / "saml_d"
COLUMNS = ["Time", "Date", "Sender_account", "Receiver_account", "Amount", "Payment_currency",
           "Received_currency", "Sender_bank_location", "Receiver_bank_location", "Payment_type",
           "Is_laundering", "Laundering_type"]
PAYMENT_TYPES = ("ACH", "Cash Deposit", "Cash Withdrawal", "Cheque", "Credit card", "Cross-border", "Debit card")
EXPECTED_ROWS = 9_504_852
EXPECTED_LAUNDERING = 9_873


def codes(series, names=None):
    """Integer codes of a string column; names fixed when given, else sorted."""
    names = list(names) if names is not None else sorted(series.unique())
    lookup = {n: i for i, n in enumerate(names)}
    out = series.map(lookup)
    if out.isna().any():
        raise ValueError(f"Unexpected values: {sorted(set(series.unique()) - set(names))[:5]}")
    return out.to_numpy(np.int8), names


def convert_frame(raw):
    """The CSV frame -> (transactions table, raw account numbers, category names)."""
    if list(raw.columns) != COLUMNS:
        raise ValueError(f"Unexpected columns: {list(raw.columns)}")
    ts = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%Y-%m-%d %H:%M:%S")
    ts = ((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
    if (np.diff(ts) < 0).any():
        raise ValueError("Rows are not in time order; file order is the tie-break and must be time-ordered")
    accounts, inverse = np.unique(np.r_[raw["Sender_account"].to_numpy(np.int64),
                                        raw["Receiver_account"].to_numpy(np.int64)], return_inverse=True)
    n = len(raw)
    names = {}
    table = pd.DataFrame({"ts": ts, "src": inverse[:n].astype(np.int32), "dst": inverse[n:].astype(np.int32),
                          "amount": raw["Amount"].to_numpy(np.float64)})
    table["pay"], names["payment_type"] = codes(raw["Payment_type"], PAYMENT_TYPES)
    table["cross"] = (raw["Sender_bank_location"] != raw["Receiver_bank_location"]).to_numpy(np.int8)
    table["ccy_diff"] = (raw["Payment_currency"] != raw["Received_currency"]).to_numpy(np.int8)
    locations = sorted(set(raw["Sender_bank_location"]) | set(raw["Receiver_bank_location"]))
    currencies = sorted(set(raw["Payment_currency"]) | set(raw["Received_currency"]))
    table["sender_loc"], names["location"] = codes(raw["Sender_bank_location"], locations)
    table["receiver_loc"], _ = codes(raw["Receiver_bank_location"], locations)
    table["pay_ccy"], names["currency"] = codes(raw["Payment_currency"], currencies)
    table["recv_ccy"], _ = codes(raw["Received_currency"], currencies)
    table["label"] = raw["Is_laundering"].to_numpy(np.int8)
    table["typology"], names["typology"] = codes(raw["Laundering_type"])
    return table, accounts, names


def convert(overwrite=False, csv=CSV, out=OUT):
    out = Path(out)
    if (out / "index.json").exists() and not overwrite:
        raise FileExistsError(f"{out / 'index.json'} exists; pass --overwrite to rebuild")
    start = time.time()
    raw = pd.read_csv(csv, dtype={"Sender_account": np.int64, "Receiver_account": np.int64,
                                  "Amount": np.float64, "Is_laundering": np.int8})
    print(f"read {len(raw):,} rows ({time.time() - start:.0f} s)", flush=True)
    table, accounts, names = convert_frame(raw)
    if csv == CSV and (len(table), int(table["label"].sum())) != (EXPECTED_ROWS, EXPECTED_LAUNDERING):
        raise ValueError("data/SAML-D.csv is not the measured file (row or laundering count differs)")
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "transactions.parquet", index=False)
    np.save(out / "account_ids.npy", accounts)
    laundering_types = sorted(table.loc[table["label"] == 1, "typology"].unique().tolist())
    atomic_json(out / "index.json", {
        "source": {"file": Path(csv).name, "sha256": sha256(csv), "rows": len(table),
                   "laundering": int(table["label"].sum())},
        "accounts": len(accounts), "names": names,
        "laundering_typology_codes": laundering_types,
        "sha256": {name: sha256(out / name) for name in ("transactions.parquet", "account_ids.npy")}})
    print(f"wrote {out} ({time.time() - start:.0f} s): {len(table):,} transactions, {len(accounts):,} accounts")


def verify(out=OUT):
    index = json.loads((Path(out) / "index.json").read_text(encoding="utf-8"))
    bad = [n for n, d in index["sha256"].items() if sha256(Path(out) / n) != d]
    if bad:
        raise RuntimeError(f"Changed since convert: {bad}")
    print(f"{len(index['sha256'])} files match index.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["convert", "verify"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    convert(args.overwrite) if args.command == "convert" else verify()


if __name__ == "__main__":
    main()
