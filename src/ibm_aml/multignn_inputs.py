"""
multignn_inputs.py
------------------
Inputs for benchmarking IBM's published Multi-GNN (Egressy et al., AAAI 2024)
on this project's account-window task. Built locally from the raw CSV, which
Colab does not have; see docs/IBM_AML_MULTIGNN_BENCHMARK.md.

Two products:

1. `transactions.parquet` -- the raw transactions formatted EXACTLY as the
   official `format_kaggle_files.py` formats them (same integer account,
   currency and payment-format codes, timestamps and float rounding), plus this
   project's account keys (`src_key`, `dst_key`) and minute index `t`, so edge
   predictions can be aggregated to the same account-window instances our
   models are scored on. `verify_against_official` proves byte-level agreement
   with the official script on a prefix of the raw file.

2. `ports.npz` -- the official port numberings (`GraphData.add_ports`) for each
   graph the benchmark builds. They are computed once here with the official
   code because its pure-Python loops take minutes per graph.

Usage:
    python -m src.ibm_aml.multignn_inputs --multignn-dir <checkout of IBM/Multi-GNN>
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.provenance import sha256

RAW_TRANS = PROJECT_ROOT / "data" / "ibm_aml" / "HI-Small_Trans.csv"
OUTPUT = PROJECT_ROOT / "data" / "processed" / "ibm_aml" / "benchmarks" / "multignn_v1"
MULTIGNN_COMMIT = "252b0252afca109d1d216c411c59ff70753b25fc"
OFFICIAL_COLUMNS = ["EdgeID", "from_id", "to_id", "Timestamp", "Amount Sent", "Sent Currency",
                    "Amount Received", "Received Currency", "Payment Format", "Is Laundering"]
# Window ends (minutes since 2022-09-01 00:00), identical to the canonical split
# and the corrected evaluation window.
BOUNDS = {"train": 9535, "val": 11716, "test_corrected": 14399, "test_full": 25458}
# Every graph the benchmark builds: edges with t <= end. Seed (labelled) edges
# are the window's own edges; earlier edges give message-passing context.
GRAPHS = {"train": (None, BOUNDS["train"]), "val": (BOUNDS["train"], BOUNDS["val"]),
          "test_corrected": (BOUNDS["val"], BOUNDS["test_corrected"]),
          "test_full": (BOUNDS["val"], BOUNDS["test_full"])}


def read_raw(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Raw CSV as strings, columns in file order (two are named 'Account')."""
    return pd.read_csv(path, dtype=str, nrows=nrows, keep_default_na=False)


def _first_seen_codes(values: np.ndarray) -> Dict[str, int]:
    return {v: i for i, v in enumerate(pd.unique(values))}


def format_like_official(raw: pd.DataFrame) -> pd.DataFrame:
    """Vectorised `format_kaggle_files.py` (same codes, ordering and rounding).

    The official script walks rows in file order and assigns integer codes on
    first sight: per row the receiving currency before the paying currency, and
    the source account before the destination account. Timestamps are seconds
    since midnight of the FIRST ROW's date plus 10. Amounts pass through '%f'.
    The output is stably sorted by timestamp.
    """
    stamp = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M")
    start = stamp.iloc[0].normalize()
    seconds = ((stamp - start).dt.total_seconds() + 10).astype(np.int64)

    n = len(raw)
    currencies = np.empty(2 * n, dtype=object)
    currencies[0::2] = raw["Receiving Currency"].to_numpy()
    currencies[1::2] = raw["Payment Currency"].to_numpy()
    currency = _first_seen_codes(currencies)
    fmt = _first_seen_codes(raw["Payment Format"].to_numpy())
    source = (raw.iloc[:, 1] + raw.iloc[:, 2]).to_numpy()
    target = (raw.iloc[:, 3] + raw.iloc[:, 4]).to_numpy()
    accounts = np.empty(2 * n, dtype=object)
    accounts[0::2], accounts[1::2] = source, target
    account = _first_seen_codes(accounts)

    def rounded(column):
        return np.array([float("%f" % float(v)) for v in raw[column].to_numpy()])

    out = pd.DataFrame({
        "EdgeID": np.arange(n, dtype=np.int64),
        "from_id": pd.Series(source).map(account).to_numpy(np.int64),
        "to_id": pd.Series(target).map(account).to_numpy(np.int64),
        "Timestamp": seconds.to_numpy(),
        "Amount Sent": rounded("Amount Paid"),
        "Sent Currency": raw["Payment Currency"].map(currency).to_numpy(np.int64),
        "Amount Received": rounded("Amount Received"),
        "Received Currency": raw["Receiving Currency"].map(currency).to_numpy(np.int64),
        "Payment Format": raw["Payment Format"].map(fmt).to_numpy(np.int64),
        "Is Laundering": raw["Is Laundering"].astype(np.int64).to_numpy(),
    })
    return out.sort_values("Timestamp", kind="stable").reset_index(drop=True)


def with_project_keys(formatted: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Attach this project's account keys and minute index, joined on EdgeID."""
    stamp = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M")
    t = ((stamp - stamp.min()).dt.total_seconds() // 60).astype(np.int64).to_numpy()
    src = (raw.iloc[:, 1] + "_" + raw.iloc[:, 2]).to_numpy()
    dst = (raw.iloc[:, 3] + "_" + raw.iloc[:, 4]).to_numpy()
    ids = formatted["EdgeID"].to_numpy()
    out = formatted.copy()
    out["t"], out["src_key"], out["dst_key"] = t[ids], src[ids], dst[ids]
    return out


def verify_against_official(multignn_dir: Path, rows: int, workdir: Path) -> Dict:
    """Run the official script on a raw prefix and require identical output."""
    import subprocess
    workdir.mkdir(parents=True, exist_ok=True)
    prefix = workdir / "prefix.csv"
    with RAW_TRANS.open("r", encoding="utf-8") as source, prefix.open("w", encoding="utf-8") as target:
        for i, line in enumerate(source):
            if i > rows:
                break
            target.write(line)
    subprocess.run([sys.executable, str(Path(multignn_dir) / "format_kaggle_files.py"), str(prefix)],
                   check=True, env={**os.environ})
    official = pd.read_csv(workdir / "formatted_transactions.csv")
    ours = format_like_official(read_raw(prefix))
    return compare_with_official(ours, official)


AMOUNTS = ("Amount Sent", "Amount Received")


def compare_with_official(ours: pd.DataFrame, official: pd.DataFrame) -> Dict:
    """Integer columns must match exactly; amounts must match as float32.

    The official loader re-reads its CSV with pandas' default float parser,
    which turns '65669.07' into 65669.06999999999. `get_data` casts every
    feature to float32 (`.float()`), where both are the same number, so the
    model sees identical inputs.
    """
    if list(official.columns) != OFFICIAL_COLUMNS or len(ours) != len(official):
        raise RuntimeError("Official output has a different layout")
    for column in OFFICIAL_COLUMNS:
        left, right = ours[column].to_numpy(), official[column].to_numpy()
        if column in AMOUNTS:
            same = np.array_equal(left.astype(np.float32), right.astype(np.float32))
        else:
            same = np.array_equal(left.astype(np.int64), right.astype(np.int64))
        if not same:
            raise RuntimeError(f"Formatted column differs from the official script: {column}")
    worst = max(float(np.max(np.abs(ours[c].to_numpy() - official[c].to_numpy())
                             / np.maximum(1.0, np.abs(official[c].to_numpy())))) for c in AMOUNTS)
    return {"rows": int(len(ours)), "integer_columns": "identical",
            "amounts": "identical as float32", "max_relative_float64_gap": worst}


# ── Build ────────────────────────────────────────────────────────────────────

def graph_sizes(keyed: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Each graph is a timestamp-sorted PREFIX; seed edges are its own window."""
    t = keyed["t"].to_numpy()
    if np.any(np.diff(t) < 0):
        raise RuntimeError("Formatted transactions are not sorted by time")
    sizes = {}
    for name, (lo, end) in GRAPHS.items():
        n = int(np.searchsorted(t, end, side="right"))
        first = 0 if lo is None else int(np.searchsorted(t, lo, side="right"))
        seeds = slice(first, n)
        sizes[name] = {"edges": n, "seed_start": first, "seeds": n - first,
                       "illicit_seeds": int(keyed["Is Laundering"].to_numpy()[seeds].sum())}
    return sizes


def check_labels(keyed: pd.DataFrame, sizes: Dict) -> Dict[str, int]:
    """Edge labels must reproduce every account-window label table exactly."""
    tables = {
        "val": pd.read_parquet(PROJECT_ROOT / "data/processed/ibm_aml/val_accounts.parquet")["is_fraud_receiver"],
        "test_corrected": pd.read_parquet(
            PROJECT_ROOT / "data/processed/ibm_aml/eval_windows/pretail_v1/labels.parquet")["is_fraud_receiver"],
        "test_full": pd.read_parquet(PROJECT_ROOT / "data/processed/ibm_aml/test_accounts.parquet")["is_fraud_receiver"],
    }
    checked = {}
    for name, expected in tables.items():
        size = sizes[name]
        window = keyed.iloc[size["seed_start"]:size["edges"]]
        derived = window.groupby("dst_key")["Is Laundering"].max()
        expected.index = expected.index.astype(str)
        if (set(derived.index) != set(expected.index)
                or not np.array_equal(derived.reindex(expected.index).to_numpy(), expected.to_numpy())):
            raise RuntimeError(f"Edge labels do not reproduce the {name} account labels")
        checked[name] = int(expected.sum())
    return checked


def official_ports(multignn_dir: str, parquet: str, n_edges: int, destination: str) -> str:
    """Port numberings for one prefix graph, computed by the official functions.

    Mirrors `GraphData.add_ports` exactly: incoming ports on the graph, outgoing
    ports on its reversed edges, timestamps as the float32 tensor `get_data`
    builds after subtracting the global minimum.
    """
    import torch
    sys.path.insert(0, multignn_dir)
    import data_util
    frame = pd.read_parquet(parquet, columns=["from_id", "to_id", "Timestamp"])
    times = torch.Tensor((frame["Timestamp"] - frame["Timestamp"].min()).to_numpy())
    edges = torch.LongTensor(frame[["from_id", "to_id"]].to_numpy().T)
    nodes = int(edges.max()) + 1
    graph = data_util.GraphData(x=torch.ones(nodes, 1), edge_index=edges[:, :n_edges],
                                edge_attr=torch.zeros(n_edges, 1), y=torch.zeros(n_edges),
                                timestamps=times[:n_edges])
    adj_in, adj_out = data_util.to_adj_nodes_with_times(graph)
    incoming = data_util.ports(graph.edge_index, adj_in)
    outgoing = data_util.ports(graph.edge_index.flipud(), adj_out)
    np.savez_compressed(destination, in_ports=incoming.numpy().ravel().astype(np.int32),
                        out_ports=outgoing.numpy().ravel().astype(np.int32))
    return destination


def build(multignn_dir: Path, check_rows: int = 300_000, output: Path = OUTPUT) -> Path:
    from concurrent.futures import ProcessPoolExecutor
    import subprocess
    multignn_dir = Path(multignn_dir)
    if output.exists():
        raise FileExistsError(f"{output} exists; inputs are immutable, use a new version name.")
    commit = subprocess.run(["git", "-C", str(multignn_dir), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    if commit != MULTIGNN_COMMIT:
        raise RuntimeError(f"Multi-GNN checkout is at {commit}, expected {MULTIGNN_COMMIT}")
    staging = output.with_name(f".{output.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        fidelity = verify_against_official(multignn_dir, check_rows, staging / "official_check")
        shutil.rmtree(staging / "official_check")
        print("Formatter matches the official script:", fidelity, flush=True)

        raw = read_raw(RAW_TRANS)
        keyed = with_project_keys(format_like_official(raw), raw)
        del raw
        if not np.array_equal(keyed["Timestamp"].to_numpy(), keyed["t"].to_numpy() * 60 + 10):
            raise RuntimeError("Official timestamps and project minutes disagree")
        sizes = graph_sizes(keyed)
        labels = check_labels(keyed, sizes)
        print("Edge labels reproduce every account-window label table:", labels, flush=True)
        keyed.to_parquet(staging / "transactions.parquet", index=False)
        del keyed

        with ProcessPoolExecutor(max_workers=len(GRAPHS)) as pool:
            jobs = {name: pool.submit(official_ports, str(multignn_dir), str(staging / "transactions.parquet"),
                                      size["edges"], str(staging / f"ports_{name}.npz"))
                    for name, size in sizes.items()}
            for name, job in jobs.items():
                job.result()
                print(f"Ports computed: {name} ({sizes[name]['edges']:,} edges)", flush=True)

        files = ["transactions.parquet"] + [f"ports_{name}.npz" for name in GRAPHS]
        import torch, torch_geometric
        manifest = {
            "schema": 1, "dataset": "ibm_aml", "benchmark": "multignn_v1",
            "multignn_repository": "https://github.com/IBM/Multi-GNN", "multignn_commit": commit,
            "formatter_check": fidelity, "label_check": labels, "bounds": BOUNDS, "graphs": sizes,
            "raw_sha256": sha256(RAW_TRANS),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
                         "torch_geometric": torch_geometric.__version__, "platform": sys.platform},
            "note": ("Ports follow the official numpy unstable sort for transactions sharing a timestamp, "
                     "as in the official code."),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": {name: {"sha256": sha256(staging / name), "size": (staging / name).stat().st_size}
                      for name in files},
        }
        (staging / "build_manifest.json").write_text(json.dumps(manifest, indent=2))
        os.replace(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print("Wrote", output, flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--multignn-dir", type=Path, required=True)
    parser.add_argument("--check-rows", type=int, default=300_000)
    args = parser.parse_args()
    build(args.multignn_dir, args.check_rows)


if __name__ == "__main__":
    main()
