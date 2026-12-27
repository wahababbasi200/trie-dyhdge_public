r"""
paysim_drain_rule.py
--------------------
Exploratory diagnostic baseline (independent review and Codex audit, 2026-11-06): how well does
PaySim's fraud signature rank receiver accounts with no learning at all?

PaySim's fraud agent empties the victim's account, so a fraudulent TRANSFER or CASH_OUT moves
the sender's whole opening balance. The rule scores each receiver by the share of its incoming
transactions with amount == oldbalanceOrg (amount > 0). Variants:
  exact / approx   strict equality, or np.isclose with default tolerances;
  full / last30    the receiver's whole filtered history, or its latest 30 incoming transactions
                   (the learned encoders read the latest 30 events);
  plus_zero        adds 1e-3 if any of those transactions left the destination balances at zero
                   before and after (uses post-transaction balances; retrospective task only).
Nothing is fitted. Four variants were first looked at on test, so every number is exploratory.
Writes results/analysis/review_2026-11-06/paysim_drain_rule.json.

Usage:
    .\.venv310\Scripts\python.exe scripts/paysim_drain_rule.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json, sha256  # noqa: E402

PRE = ROOT / "data" / "processed" / "preprocessing"
OUT = ROOT / "results" / "analysis" / "review_2026-11-06" / "paysim_drain_rule.json"
MAX_EVENTS = 30


def scores(frame):
    g = frame.groupby("nameDest")
    return {
        "exact": g["exact"].mean(),
        "approx": g["approx"].mean(),
        "exact_plus_zero": g["exact"].mean() + 1e-3 * g["dest_static"].max(),
    }


def main():
    source = PRE / "paysim_filtered.parquet"
    tx = pd.read_parquet(source, columns=["step", "amount", "oldbalanceOrg", "nameDest",
                                          "oldbalanceDest", "newbalanceDest", "isFraud"])
    tx["exact"] = (tx["amount"] == tx["oldbalanceOrg"]) & (tx["amount"] > 0)
    tx["approx"] = np.isclose(tx["amount"], tx["oldbalanceOrg"]) & (tx["amount"] > 0)
    tx["dest_static"] = (tx["oldbalanceDest"] == 0) & (tx["newbalanceDest"] == 0) & (tx["amount"] > 0)
    fraud = tx["isFraud"] == 1
    record = {
        "inputs": {"paysim_filtered.parquet": sha256(source)},
        "transactions": {
            "n": int(len(tx)), "fraud": int(fraud.sum()),
            "exact_rate_fraud": float(tx.loc[fraud, "exact"].mean()),
            "exact_count_normal": int(tx.loc[~fraud, "exact"].sum()),
            "approx_count_normal": int(tx.loc[~fraud, "approx"].sum()),
        },
        "splits": {},
    }
    t = record["transactions"]
    print(f"transactions: exact drain in {t['exact_rate_fraud']:.4f} of fraud; normal exact "
          f"{t['exact_count_normal']}, normal within np.isclose tolerance {t['approx_count_normal']}")

    tx = tx.sort_values("step", kind="mergesort")
    histories = {"full": scores(tx), "last30": scores(tx.groupby("nameDest").tail(MAX_EVENTS))}
    for split in ("train", "val", "test"):
        accounts = pd.read_parquet(PRE / f"{split}_accounts.parquet")
        if "account_id" in accounts.columns:
            accounts = accounts.set_index("account_id")
        y = accounts["is_fraud_receiver"].astype(int)
        row = {"n": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean())}
        for history, by_rule in histories.items():
            for rule, s in by_rule.items():
                s = s.reindex(accounts.index).fillna(0)
                row[f"{history}_{rule}_ap"] = float(average_precision_score(y, s))
                row[f"{history}_{rule}_roc_auc"] = float(roc_auc_score(y, s))
        record["splits"][split] = row
        print(f"{split:<5} receivers {row['n']:>7,} prevalence {row['prevalence']:.4f}  AP exact: "
              f"full {row['full_exact_ap']:.3f}, last30 {row['last30_exact_ap']:.3f}; "
              f"+zero: full {row['full_exact_plus_zero_ap']:.3f}, last30 {row['last30_exact_plus_zero_ap']:.3f}")
    atomic_json(OUT, record)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
