"""
raw.py
------
Convert the BERT4ETH (B4E) Ethereum phishing CSVs into Parquet.

The four headerless files in `data/eth_dataset/` are BigQuery exports of
`crypto_ethereum.transactions` for the accounts BERT4ETH (Hu et al., WWW 2023)
labelled: every incoming and outgoing transaction of 3,9xx phishing EOAs and of a
sample of normal EOAs. LMAE4Eth (Jia et al., IEEE TIFS 2025) calls this dataset B4E.

Fifteen columns:
    hash, nonce, block_hash, block_number, transaction_index, from_address,
    to_address, value (wei), gas, gas_price (wei), input, block_timestamp (unix s),
    max_fee_per_gas, max_priority_fee_per_gas, transaction_type
The last three are filled only for EIP-1559 transactions (type 2, from August 2021).

The `input` call data makes the normal-out file 5 GB. Only its 4-byte method id and
its length are kept. Each file keeps its "subject": the labelled account whose
history the row belongs to (`to` for *_in files, `from` for *_out files).

Outputs (refuses to overwrite unless --overwrite):
    data/processed/eth_phish/raw/{phisher_in,phisher_out,normal_in,normal_out}.parquet
    data/processed/eth_phish/raw/manifest.json   (source sha256, row counts, schema)

Usage:
    python -m src.eth_phish.raw convert
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json, sha256  # noqa: E402

SOURCE_DIR = ROOT / "data" / "eth_dataset"
OUTPUT_DIR = ROOT / "data" / "processed" / "eth_phish" / "raw"
FILES = {
    "phisher_in": ("phisher_transaction_in.csv", "to_address", 1),
    "phisher_out": ("phisher_transaction_out.csv", "from_address", 1),
    "normal_in": ("normal_eoa_transaction_in_slice_1000K.csv", "to_address", 0),
    "normal_out": ("normal_eoa_transaction_out_slice_1000K.csv", "from_address", 0),
}
COLUMNS = ["hash", "nonce", "block_hash", "block_number", "transaction_index", "from_address",
           "to_address", "value", "gas", "gas_price", "input", "block_timestamp",
           "max_fee_per_gas", "max_priority_fee_per_gas", "transaction_type"]
TYPES = {"hash": pa.string(), "nonce": pa.int64(), "block_hash": pa.string(),
         "block_number": pa.int64(), "transaction_index": pa.int64(), "from_address": pa.string(),
         "to_address": pa.string(), "value": pa.string(), "gas": pa.int64(), "gas_price": pa.string(),
         "input": pa.string(), "block_timestamp": pa.int64(), "max_fee_per_gas": pa.string(),
         "max_priority_fee_per_gas": pa.string(), "transaction_type": pa.int64()}
WEI = 1e18
GWEI = 1e9


def _batch(table: pa.Table, subject_col: str, label: int) -> pa.Table:
    """Keep the useful columns; amounts in ETH and gwei; call data reduced to method id and length."""
    value = pc.divide(pc.cast(table["value"], pa.float64()), WEI)
    gas_price = pc.divide(pc.cast(table["gas_price"], pa.float64()), GWEI)
    inp = pc.fill_null(table["input"], "0x")
    return pa.table({
        "tx_hash": table["hash"],
        "subject": table[subject_col],
        "label": pa.array([label] * table.num_rows, pa.int8()),
        "nonce": table["nonce"],
        "block_number": table["block_number"],
        "tx_index": pc.cast(table["transaction_index"], pa.int32()),
        "from_address": table["from_address"],
        "to_address": table["to_address"],
        "value_eth": value,
        "gas": table["gas"],
        "gas_price_gwei": gas_price,
        "method_id": pc.utf8_slice_codeunits(inp, 0, 10),
        "input_len": pc.cast(pc.divide(pc.subtract(pc.utf8_length(inp), 2), 2), pa.int32()),
        "timestamp": table["block_timestamp"],
        "max_fee_gwei": pc.divide(pc.cast(table["max_fee_per_gas"], pa.float64()), GWEI),
        "max_priority_fee_gwei": pc.divide(pc.cast(table["max_priority_fee_per_gas"], pa.float64()), GWEI),
        "tx_type": pc.cast(pc.fill_null(table["transaction_type"], 0), pa.int8()),
    })


def convert(overwrite: bool = False, block_mb: int = 64) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"{manifest_path} exists; pass --overwrite to rebuild")
    record = {"source_dir": "data/eth_dataset", "files": {}}
    for name, (filename, subject_col, label) in FILES.items():
        source = SOURCE_DIR / filename
        target = OUTPUT_DIR / f"{name}.parquet"
        start = time.time()
        print(f"{name}: hashing {filename} ({source.stat().st_size / 1e9:.2f} GB)", flush=True)
        digest = sha256(source)
        reader = pacsv.open_csv(
            source,
            read_options=pacsv.ReadOptions(column_names=COLUMNS, block_size=block_mb << 20),
            convert_options=pacsv.ConvertOptions(column_types=TYPES, strings_can_be_null=True))
        writer, rows = None, 0
        try:
            for raw in reader:
                out = _batch(pa.Table.from_batches([raw]), subject_col, label)
                if writer is None:
                    writer = pq.ParquetWriter(target, out.schema, compression="zstd")
                writer.write_table(out)
                rows += out.num_rows
                if rows and rows % 2_000_000 < raw.num_rows:
                    print(f"  {rows:,} rows, {time.time() - start:.0f} s", flush=True)
        finally:
            if writer is not None:
                writer.close()
        record["files"][name] = {"source": filename, "source_bytes": source.stat().st_size,
                                 "source_sha256": digest, "rows": rows, "label": label,
                                 "subject_column": subject_col, "parquet_sha256": sha256(target)}
        print(f"{name}: {rows:,} rows in {time.time() - start:.0f} s", flush=True)
    atomic_json(manifest_path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["convert"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    convert(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
