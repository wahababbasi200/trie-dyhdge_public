"""
eda.py
------
Analysis functions behind `notebooks/08_ibm_aml_eda.ipynb`.

Every function prints as it goes (so the notebook shows progress live) and
returns a plain dict, so the notebook stays a thin sequence of calls and the
numbers can also be regenerated headlessly. Nothing here writes to the
canonical data tree; only `save_figures` writes, and only under results/.

Reproduces `docs/IBM_AML_EDA_2026-09-19.md`.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ibm_aml.preprocessing import load_transactions, window_boundaries

RAW_DIR = PROJECT_ROOT / "data" / "ibm_aml"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures" / "ibm_aml"

# PaySim reference numbers, for the side-by-side that justifies the structural
# encoder. Sources: MASTER_PLAN §4 and results/step1_merged_eda/.
PAYSIM_REFERENCE = {
    "edges_per_node": 1.0,
    "fraud_receiver_multi_txn_pct": 0.5,
    "single_illicit_pct": 99.5,
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def file_inventory(raw_dir: Path | None = None) -> Dict:
    """Sizes and checksums of the raw files — run before trusting any number."""
    raw_dir = RAW_DIR if raw_dir is None else Path(raw_dir)
    out: Dict[str, Dict] = {}
    for name in ("HI-Small_Trans.csv", "HI-Small_accounts.csv"):
        path = raw_dir / name
        if not path.exists():
            print(f"  MISSING: {path}")
            continue
        digest = sha256(path)
        out[name] = {"bytes": path.stat().st_size, "sha256": digest}
        print(f"  {name:<26} {path.stat().st_size:>13,} bytes  sha256 {digest[:16]}...")
    return out


def load(trans_path: Path | None = None) -> pd.DataFrame:
    """Raw transactions with composite keys and the minute index."""
    path = trans_path or (RAW_DIR / "HI-Small_Trans.csv")
    print(f"Loading {path} ...")
    df = load_transactions(path)
    print(f"  {len(df):,} transactions, "
          f"{df.memory_usage(deep=True).sum()/1e9:.2f} GB in memory")
    return df


def summarize_scale(df: pd.DataFrame) -> Dict:
    """Row counts, label rates at transaction and receiver-account level."""
    accounts = pd.Index(pd.unique(pd.concat([df["src"], df["dst"]], ignore_index=True)))
    recv_counts = df.loc[df["is_laundering"] == 1, "dst"].value_counts()
    n_receivers = int(df["dst"].nunique())
    self_loops = int((df["src"] == df["dst"]).sum())
    out = {
        "n_transactions": int(len(df)),
        "n_accounts": int(len(accounts)),
        "n_laundering": int(df["is_laundering"].sum()),
        "laundering_rate": float(df["is_laundering"].mean()),
        "self_loops": self_loops,
        "self_loop_rate": float(self_loops / len(df)),
        "n_receivers": n_receivers,
        "n_fraud_receivers": int(len(recv_counts)),
        "fraud_receiver_rate": float(len(recv_counts) / n_receivers),
        "single_illicit_pct": float(100 * (recv_counts == 1).mean()),
    }
    print(f"  transactions           {out['n_transactions']:>10,}")
    print(f"  distinct accounts      {out['n_accounts']:>10,}")
    print(f"  laundering txns        {out['n_laundering']:>10,}  "
          f"({100*out['laundering_rate']:.4f}%)")
    print(f"  self-transactions      {out['self_loops']:>10,}  "
          f"({100*out['self_loop_rate']:.2f}%)")
    print(f"  receiver accounts      {out['n_receivers']:>10,}")
    print(f"  fraud receivers        {out['n_fraud_receivers']:>10,}  "
          f"({100*out['fraud_receiver_rate']:.3f}% of receivers)")
    print(f"  ... with exactly 1 illicit txn: {out['single_illicit_pct']:.1f}%"
          f"   (PaySim: {PAYSIM_REFERENCE['single_illicit_pct']}%)")
    return out


def degree_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-account in/out/total degree — shared by several sections."""
    deg = pd.concat([df["src"].value_counts(), df["dst"].value_counts()], axis=1)
    deg.columns = ["out", "in"]
    deg = deg.fillna(0)
    deg["total"] = deg["out"] + deg["in"]
    return deg


def summarize_graph(df: pd.DataFrame, deg: Optional[pd.DataFrame] = None) -> Dict:
    """The check that decides whether the structural encoder is worth building."""
    deg = degree_table(df) if deg is None else deg
    pair_counts = (df["src"] + "->" + df["dst"]).value_counts()
    fraud_ids = pd.Index(df.loc[df["is_laundering"] == 1, "dst"].unique())
    fr = deg.reindex(fraud_ids).fillna(0)

    # Total degree counts a self-transaction twice (once out, once in), so
    # "degree > 1" overstates how many accounts genuinely transact more than
    # once: 73,339 accounts have a single self-transaction and nothing else.
    # Report the distinct-event figure as the honest one.
    self_mask = (df["src"] == df["dst"]).to_numpy()
    events = pd.concat([df["src"], df["dst"][~self_mask]],
                       ignore_index=True).value_counts().reindex(deg.index).fillna(0)

    out = {
        "n_nodes": int(len(deg)),
        "n_edges": int(len(df)),
        "edges_per_node": float(len(df) / len(deg)),
        "mean_out_degree": float(df["src"].value_counts().mean()),
        "mean_in_degree": float(df["dst"].value_counts().mean()),
        "accounts_multi_event_pct": float(100 * (events > 1).mean()),
        "accounts_multi_txn_pct": float(100 * (deg["total"] > 1).mean()),
        "n_unique_pairs": int(len(pair_counts)),
        "repeated_pair_pct": float(100 * (pair_counts > 1).mean()),
        "txns_on_repeated_pairs_pct": float(
            100 * pair_counts[pair_counts > 1].sum() / len(df)),
        "degree_percentiles": {str(q): float(deg["total"].quantile(q))
                               for q in (0.5, 0.75, 0.9, 0.99)},
        "fraud_receiver_mean_degree": float(fr["total"].mean()),
        "fraud_receiver_multi_txn_pct": float(100 * (fr["total"] > 1).mean()),
    }
    print(f"  {'property':<34}{'PaySim':>12}{'IBM-AML':>12}")
    print(f"  {'-'*58}")
    print(f"  {'edges per node':<34}{'~1 (star)':>12}{out['edges_per_node']:>12.2f}")
    print(f"  {'accounts with >1 transaction':<34}{'minority':>12}"
          f"{out['accounts_multi_event_pct']:>11.1f}%")
    print(f"  {'  (same, by total degree*)':<34}{'':>12}"
          f"{out['accounts_multi_txn_pct']:>11.1f}%")
    print(f"  {'pairs transacting >1 time':<34}{'~0':>12}"
          f"{out['repeated_pair_pct']:>11.1f}%")
    print(f"  {'txns on repeated pairs':<34}{'~0':>12}"
          f"{out['txns_on_repeated_pairs_pct']:>11.1f}%")
    print(f"  {'fraud receivers with >1 txn':<34}"
          f"{PAYSIM_REFERENCE['fraud_receiver_multi_txn_pct']:>11.1f}%"
          f"{out['fraud_receiver_multi_txn_pct']:>11.1f}%")
    print(f"  {'fraud receiver mean degree':<34}{'~1':>12}"
          f"{out['fraud_receiver_mean_degree']:>12.2f}")
    p = out["degree_percentiles"]
    print(f"\n  total-degree percentiles: p50={p['0.5']:.0f}  p75={p['0.75']:.0f}  "
          f"p90={p['0.9']:.0f}  p99={p['0.99']:.0f}")
    print("  * total degree counts a self-transaction twice; 73,339 accounts have "
          "one\n    self-transaction and nothing else. Quote the distinct-event figure.")
    return out


def summarize_categoricals(df: pd.DataFrame) -> Dict:
    """Vocabulary sizing for the semantic encoder and edge features."""
    fmt = df["fmt"].value_counts()
    mismatch = (df["curr_recv"].astype(str) != df["curr_paid"].astype(str))
    cross = (df["from_bank"].astype(str) != df["to_bank"].astype(str))
    out = {
        "payment_formats": {str(k): int(v) for k, v in fmt.items()},
        "n_currencies": int(df["curr_paid"].nunique()),
        "n_banks": int(pd.unique(pd.concat(
            [df["from_bank"], df["to_bank"]], ignore_index=True)).size),
        "currency_mismatch_rate": float(mismatch.mean()),
        "cross_bank_rate": float(cross.mean()),
        "amount_quantiles": {str(q): float(df["amt_paid"].quantile(q))
                             for q in (0.2, 0.5, 0.8, 0.95)},
        "amount_max": float(df["amt_paid"].max()),
    }
    print(f"  payment formats ({len(fmt)}):")
    for k, v in fmt.items():
        print(f"    {str(k):<16}{v:>10,}  ({100*v/len(df):.2f}%)")
    print(f"  currencies {out['n_currencies']}   banks {out['n_banks']:,} "
          f"(too many to one-hot -> cross-bank flag instead)")
    print(f"  currency mismatch {100*out['currency_mismatch_rate']:.2f}%   "
          f"cross-bank {100*out['cross_bank_rate']:.2f}%")
    print(f"  amount median {out['amount_quantiles']['0.5']:,.2f}   "
          f"max {out['amount_max']:,.2f}  (log scaling mandatory)")
    return out


def summarize_temporal(df: pd.DataFrame) -> Dict:
    """Span and per-day volume — the front-loading that rules out wall-clock cuts."""
    by_day = df.groupby(df["ts"].dt.date).size()
    dense = int((df["ts"] < pd.Timestamp("2022-09-11")).sum())
    out = {
        "start": str(df["ts"].min()), "end": str(df["ts"].max()),
        "span_days": float((df["ts"].max() - df["ts"].min()).total_seconds() / 86400),
        "txns_per_day": {str(k): int(v) for k, v in by_day.items()},
        "pct_before_sep11": float(100 * dense / len(df)),
    }
    print(f"  {out['start']} -> {out['end']}  ({out['span_days']:.2f} days)")
    for day, count in by_day.items():
        bar = "#" * max(1, int(40 * count / by_day.max())) if count else ""
        print(f"    {day}  {count:>9,}  {bar}")
    print(f"  {out['pct_before_sep11']:.3f}% of transactions land before 2022-09-11 "
          f"— the tail cannot carry a split boundary")
    return out


def diagnose_split(df: pd.DataFrame, deg: Optional[pd.DataFrame] = None) -> Dict:
    """Why PaySim's last-activity split does not transfer to this dataset.

    An account with k transactions draws k timestamps, so its maximum sorts
    later. Where fraud receivers are high-degree, sorting on last activity
    sorts on degree — and the fraud rate follows.
    """
    long = pd.concat([
        pd.DataFrame({"acct": df["src"], "t": df["t"]}),
        pd.DataFrame({"acct": df["dst"], "t": df["t"]}),
    ], ignore_index=True)
    agg = long.groupby("acct", observed=True)["t"].agg(["max", "count"])
    agg.columns = ["last", "degree"]
    fraud_ids = pd.Index(df.loc[df["is_laundering"] == 1, "dst"].unique())
    agg["is_fraud"] = 0
    agg.loc[agg.index.intersection(fraud_ids), "is_fraud"] = 1

    order = agg.sort_values("last", kind="stable")
    pct = np.arange(len(order)) / len(order)
    corr = float(np.corrcoef(pct, np.log1p(order["degree"].to_numpy()))[0, 1])
    dec = order.groupby((pct * 10).astype(int)).agg(
        median_degree=("degree", "median"), fraud_rate=("is_fraud", "mean"))

    n = len(order)
    paysim_style = {}
    for name, lo, hi in (("train", 0, int(.70*n)), ("val", int(.70*n), int(.85*n)),
                         ("test", int(.85*n), n)):
        chunk = order.iloc[lo:hi]
        paysim_style[name] = {
            "n": int(len(chunk)), "positive": int(chunk["is_fraud"].sum()),
            "rate_pct": float(100 * chunk["is_fraud"].mean()),
            "median_degree": float(chunk["degree"].median()),
        }
    shift = paysim_style["test"]["rate_pct"] / max(paysim_style["train"]["rate_pct"], 1e-9)

    print(f"  corr(last-activity percentile, log degree) = {corr:+.3f}\n")
    print(f"  {'decile':>7}{'median degree':>15}{'fraud rate %':>14}")
    for i, row in dec.iterrows():
        print(f"  {i:>7}{row['median_degree']:>15.0f}{100*row['fraud_rate']:>14.3f}")
    print(f"\n  A PaySim-style 70/15/15 cut on last activity would give:")
    for name in ("train", "val", "test"):
        s = paysim_style[name]
        print(f"    {name:<6}{s['n']:>9,} accounts  {s['positive']:>6,} positive  "
              f"{s['rate_pct']:>7.3f}%   median degree {s['median_degree']:.0f}")
    print(f"  base-rate shift train -> test: x{shift:.2f}   "
          f"-> rejected; see the window-instance design")
    return {"corr_lastactivity_logdegree": corr,
            "deciles": {int(i): {"median_degree": float(r["median_degree"]),
                                 "fraud_rate_pct": float(100 * r["fraud_rate"])}
                        for i, r in dec.iterrows()},
            "paysim_style_split": paysim_style,
            "paysim_style_shift": float(shift),
            "degree_by_account": None}


def adopted_windows(df: pd.DataFrame) -> Dict:
    """The window-instance boundaries actually used by preprocessing."""
    bounds = window_boundaries(df)
    t0 = df["ts"].min()
    out = {"window_ends_t": bounds,
           "window_ends_ts": {s: str(t0 + pd.Timedelta(minutes=int(b)))
                              for s, b in bounds.items()}}
    for split in ("train", "val", "test"):
        print(f"  {split:<6} window ends at t={bounds[split]:>6} minutes  "
              f"({out['window_ends_ts'][split]})")
    return out


def save_figures(df: pd.DataFrame, deg: Optional[pd.DataFrame] = None,
                 figures_dir: Path | None = None) -> Path:
    """Four panels: degree distribution, daily volume, the degree confound,
    and fraud-receiver degree against the population."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = FIGURES_DIR if figures_dir is None else Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    deg = degree_table(df) if deg is None else deg

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    ax.hist(np.log10(deg["total"].clip(lower=1)), bins=60, color="#4C72B0")
    ax.axvline(0, color="crimson", ls="--", label="degree 1 (PaySim's mode)")
    ax.set_xlabel("log10 total degree")
    ax.set_ylabel("accounts")
    ax.set_title("Account degree distribution")
    ax.legend()

    ax = axes[0, 1]
    by_day = df.groupby(df["ts"].dt.date).size()
    ax.bar(range(len(by_day)), by_day.to_numpy(), color="#55A868")
    ax.set_xticks(range(len(by_day)))
    ax.set_xticklabels([str(d)[5:] for d in by_day.index], rotation=60, fontsize=8)
    ax.set_ylabel("transactions")
    ax.set_title("Daily volume (front-loaded; tail cannot hold a boundary)")

    ax = axes[1, 0]
    long = pd.concat([
        pd.DataFrame({"acct": df["src"], "t": df["t"]}),
        pd.DataFrame({"acct": df["dst"], "t": df["t"]}),
    ], ignore_index=True)
    agg = long.groupby("acct", observed=True)["t"].agg(["max", "count"])
    agg.columns = ["last", "degree"]
    fraud_ids = pd.Index(df.loc[df["is_laundering"] == 1, "dst"].unique())
    agg["is_fraud"] = 0
    agg.loc[agg.index.intersection(fraud_ids), "is_fraud"] = 1
    order = agg.sort_values("last", kind="stable")
    pct = np.arange(len(order)) / len(order)
    dec = order.groupby((pct * 10).astype(int)).agg(
        median_degree=("degree", "median"), fraud_rate=("is_fraud", "mean"))
    ax.plot(dec.index, dec["median_degree"], "o-", color="#C44E52", label="median degree")
    ax.set_xlabel("last-activity decile (0 = earliest)")
    ax.set_ylabel("median degree", color="#C44E52")
    twin = ax.twinx()
    twin.plot(dec.index, 100 * dec["fraud_rate"], "s--", color="#4C72B0",
              label="fraud rate %")
    twin.set_ylabel("fraud rate %", color="#4C72B0")
    ax.set_title("The degree confound: sorting by last activity sorts by degree")

    ax = axes[1, 1]
    fr = deg.reindex(fraud_ids).fillna(0)["total"]
    ax.hist(np.log10(deg["total"].clip(lower=1)), bins=50, density=True,
            alpha=0.55, label="all accounts", color="#4C72B0")
    ax.hist(np.log10(fr.clip(lower=1)), bins=50, density=True, alpha=0.65,
            label="fraud receivers", color="#C44E52")
    ax.set_xlabel("log10 total degree")
    ax.set_ylabel("density")
    ax.set_title("Fraud receivers are high-degree (PaySim: single-use)")
    ax.legend()

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir / f"ibm_aml_eda_overview.{ext}", dpi=140,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  figures -> {figures_dir / 'ibm_aml_eda_overview.png'}")
    return figures_dir / "ibm_aml_eda_overview.png"
