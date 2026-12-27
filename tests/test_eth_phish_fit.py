"""B4E helpers: the raw batch transform, the shared population rule and the first-activity split."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.eth_phish import fit, raw


def test_raw_batch_keeps_method_id_and_converts_units():
    table = pa.table({
        "hash": ["0xh1", "0xh2"], "nonce": [1, 2], "block_hash": ["b", "b"], "block_number": [10, 11],
        "transaction_index": [0, 3], "from_address": ["0xa", "0xb"], "to_address": ["0xb", None],
        "value": ["1000000000000000000", "0"], "gas": [21000, 50000], "gas_price": ["2000000000", "1000000000"],
        "input": ["0x", "0xa9059cbb0000"], "block_timestamp": [100, 200],
        "max_fee_per_gas": [None, "3000000000"], "max_priority_fee_per_gas": [None, "1000000000"],
        "transaction_type": [None, 2],
    })
    out = raw._batch(table, "from_address", 1).to_pandas()
    assert out["value_eth"].tolist() == [1.0, 0.0]
    assert out["gas_price_gwei"].tolist() == [2.0, 1.0]
    assert out["method_id"].tolist() == ["0x", "0xa9059cbb"]
    assert out["input_len"].tolist() == [0, 6]
    assert out["tx_type"].tolist() == [0, 2]
    assert out["subject"].tolist() == ["0xa", "0xb"] and out["label"].tolist() == [1, 1]
    assert np.isnan(out["max_fee_gwei"].iloc[0]) and out["max_fee_gwei"].iloc[1] == 3.0


def _labelled():
    # ids 0-2 phishers, 3-6 normal accounts (labelled ids come first, as prepare.index writes them)
    return pd.DataFrame({"rows_own": [2, 5, 12, 3, 4, 20000, 6], "label": [1, 1, 1, 0, 0, 0, 0],
                         "first": [50, 10, 30, 20, 40, 60, 70]}, index=pd.Index(range(7), name="id"))


def test_population_applies_the_same_rule_to_both_classes():
    tx = pd.DataFrame({"src": [1, 3, 4, 5, 6, 9], "dst": [9, 9, 9, 9, 9, 2]})   # id 2 never sends
    pop = fit.population(_labelled(), tx)
    # 0: < 3 rows; 2: never sent; 5: > 10,000 rows
    assert pop.index.tolist() == [1, 3, 4, 6]


def test_first_activity_split_orders_by_time_and_reports_boundaries():
    split, b1, b2 = fit.first_activity_split(_labelled(), 0.5, 0.25)   # ties would break on the id index
    # order by first: ids 1 (10), 3 (20), 2 (30), 4 (40), 0 (50), 5 (60), 6 (70); n = 7 -> cuts 3 and 5
    assert split.loc[[1, 3, 2]].eq("train").all()
    assert split.loc[[4, 0]].eq("val").all()
    assert split.loc[[5, 6]].eq("test").all()
    assert (b1, b2) == (30, 50)
