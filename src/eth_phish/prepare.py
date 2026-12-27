"""
prepare.py
----------
Index the B4E Parquet files (see raw.py) into compact integer tables.

    transactions.parquet   one row per on-chain transaction, deduplicated on
                           (block_number, tx_index), addresses as int32 ids
    addresses.parquet      id -> address, label (1 phisher, 0 normal, -1 unlabelled)
    labelled.parquet       one row per labelled account: label, rows in its own files,
                           transactions in the deduplicated table, first and last timestamp
    method_ids.json        the method-id vocabulary (plain transfer = 0, rare ids = "other")

A transaction between two labelled accounts appears in both accounts' files; the
(block, index) pair identifies it uniquely on chain, so no hash strings are kept.

Usage:
    python -m src.eth_phish.prepare index
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish.raw import FILES, OUTPUT_DIR as RAW_DIR  # noqa: E402
from src.provenance import atomic_json, sha256  # noqa: E402

OUT_DIR = ROOT / "data" / "processed" / "eth_phish"
N_METHODS = 48            # most frequent method ids kept by name; the rest share "other"
KEEP = ["subject", "label", "block_number", "tx_index", "from_address", "to_address", "value_eth",
        "gas", "gas_price_gwei", "method_id", "input_len", "timestamp", "tx_type", "nonce"]


def _ids(column: pa.ChunkedArray, vocab: pa.Array) -> np.ndarray:
    """Positions of `column` in `vocab`; -1 for nulls (contract creations have no `to`)."""
    pos = pc.index_in(column, value_set=vocab).to_pandas()
    return pos.fillna(-1).astype(np.int32).to_numpy()


def index(overwrite: bool = False) -> dict:
    manifest_path = OUT_DIR / "index.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"{manifest_path} exists; pass --overwrite to rebuild")
    start = time.time()
    tables = {name: pq.read_table(RAW_DIR / f"{name}.parquet", columns=KEEP) for name in FILES}
    print(f"read {sum(t.num_rows for t in tables.values()):,} rows ({time.time() - start:.0f} s)", flush=True)

    # Address vocabulary: labelled subjects first (phishers, then normals), then every counterparty.
    phishers = pc.unique(pa.chunked_array(tables["phisher_in"]["subject"].chunks + tables["phisher_out"]["subject"].chunks))
    normals = pc.unique(pa.chunked_array(tables["normal_in"]["subject"].chunks + tables["normal_out"]["subject"].chunks))
    overlap = pc.sum(pc.is_in(normals, value_set=phishers)).as_py() or 0
    if overlap:
        raise ValueError(f"{overlap} accounts are labelled both phisher and normal")
    others = pa.chunked_array([c for t in tables.values() for col in ("from_address", "to_address")
                               for c in t[col].chunks])
    vocab = pc.unique(pa.chunked_array([phishers, normals, pc.drop_null(pc.unique(others))]))
    n_ph, n_no = len(phishers), len(normals)
    print(f"{len(vocab):,} addresses; {n_ph:,} phishers, {n_no:,} normals ({time.time() - start:.0f} s)", flush=True)

    # Method-id vocabulary over all rows; "0x" (plain transfer) is code 0.
    counts = pc.value_counts(pa.chunked_array([c for t in tables.values() for c in t["method_id"].chunks]))
    counts = counts.to_pandas().map(lambda d: (d["values"], d["counts"]))
    counts = pd.Series({v: c for v, c in counts}).sort_values(ascending=False)
    names = ["0x"] + [m for m in counts.index if m != "0x"][:N_METHODS]
    method_vocab = pa.array(names)

    frames, own_rows = [], []
    for name, table in tables.items():
        frame = pd.DataFrame({
            "block_number": table["block_number"].to_numpy(),
            "tx_index": table["tx_index"].to_numpy(),
            "src": _ids(table["from_address"], vocab),
            "dst": _ids(table["to_address"], vocab),
            "timestamp": table["timestamp"].to_numpy(),
            "value_eth": table["value_eth"].to_numpy(),
            "gas": table["gas"].to_numpy(),
            "gas_price_gwei": table["gas_price_gwei"].to_numpy(),
            "method": _ids(table["method_id"], method_vocab),
            "input_len": table["input_len"].to_numpy(),
            "tx_type": table["tx_type"].to_numpy(),
            "nonce": table["nonce"].to_numpy(),
        })
        frame.loc[frame["method"] < 0, "method"] = len(names)          # "other"
        frame["method"] = frame["method"].astype(np.int16)
        subject = _ids(table["subject"], vocab)
        own_rows.append(pd.DataFrame({"id": subject, "is_in": np.int8(name.endswith("_in")),
                                      "timestamp": frame["timestamp"].to_numpy()}))
        frames.append(frame)
        print(f"  {name}: {len(frame):,} rows indexed ({time.time() - start:.0f} s)", flush=True)
    del tables
    tx = pd.concat(frames, ignore_index=True)
    del frames
    key = ["block_number", "tx_index"]
    dup = tx.duplicated(key, keep="first")
    # Duplicates must be the same transaction seen from both ends.
    check = tx[tx.duplicated(key, keep=False)].groupby(key)[["src", "dst", "value_eth", "timestamp"]].nunique()
    if (check > 1).any().any():
        raise ValueError("Rows sharing (block_number, tx_index) disagree on src/dst/value/timestamp")
    tx = tx[~dup].sort_values(["timestamp", "block_number", "tx_index"], kind="stable").reset_index(drop=True)
    print(f"{len(tx):,} unique transactions ({int(dup.sum()):,} duplicate rows) ({time.time() - start:.0f} s)", flush=True)

    own = pd.concat(own_rows, ignore_index=True)
    labelled = own.groupby("id").agg(rows_own=("timestamp", "size"), rows_in=("is_in", "sum"),
                                     first=("timestamp", "min"), last=("timestamp", "max"))
    labelled["label"] = (labelled.index < n_ph).astype(np.int8)
    both = pd.concat([tx["src"], tx["dst"][tx["dst"] >= 0]])
    labelled["rows_table"] = both.value_counts().reindex(labelled.index).fillna(0).astype(np.int64)
    labelled.index.name = "id"

    label = np.full(len(vocab), -1, dtype=np.int8)
    label[:n_ph], label[n_ph:n_ph + n_no] = 1, 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tx.to_parquet(OUT_DIR / "transactions.parquet", index=False)
    pd.DataFrame({"address": vocab.to_pandas(), "label": label}).to_parquet(OUT_DIR / "addresses.parquet")
    labelled.reset_index().to_parquet(OUT_DIR / "labelled.parquet", index=False)
    atomic_json(OUT_DIR / "method_ids.json", {"names": names, "other_code": len(names),
                                              "counts": {m: int(counts[m]) for m in names}})
    record = {"transactions": len(tx), "duplicate_rows": int(dup.sum()), "addresses": len(vocab),
              "phishers": n_ph, "normals": n_no,
              "raw_manifest_sha256": sha256(RAW_DIR / "manifest.json"),
              "sha256": {f: sha256(OUT_DIR / f) for f in ("transactions.parquet", "addresses.parquet",
                                                          "labelled.parquet", "method_ids.json")},
              "code_sha256": sha256(Path(__file__))}
    atomic_json(manifest_path, record)
    print(f"done ({time.time() - start:.0f} s)")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["index"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    index(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
