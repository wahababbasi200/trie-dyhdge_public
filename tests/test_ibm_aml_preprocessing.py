"""Tests for the IBM-AML window-instance canonical split.

The design and its justification are in docs/IBM_AML_EDA_2026-09-19.md §5:
cut TIME into windows rather than sorting accounts by last activity, because
IBM-AML accounts persist and last-activity rank is confounded with degree.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.ibm_aml.preprocessing import (
    build,
    build_split_table,
    load_transactions,
    window_boundaries,
)
from src.structural_encoder.data.graph_builder import (
    load_ibm_aml_edges,
    split_boundaries,
)


# ── Synthetic HI-Small-shaped CSV ────────────────────────────────────────────

ROWS = [
    # ts, from_bank, from_acct, to_bank, to_acct, amt_r, cur_r, amt_p, cur_p, fmt, lbl
    ("2022/09/01 00:00", "010", "A1", "010", "B1", 100.0, "US Dollar", 100.0, "US Dollar", "Cheque", 0),
    ("2022/09/01 01:00", "011", "A2", "010", "B1", 200.0, "Euro", 200.0, "Euro", "ACH", 0),
    ("2022/09/01 02:00", "010", "B1", "012", "C1", 150.0, "US Dollar", 150.0, "US Dollar", "Wire", 0),
    ("2022/09/01 03:00", "013", "A3", "012", "C1", 900.0, "Euro", 900.0, "US Dollar", "Cash", 1),
    ("2022/09/02 00:00", "010", "A1", "014", "D1", 300.0, "US Dollar", 300.0, "US Dollar", "Cheque", 0),
    ("2022/09/02 01:00", "011", "A2", "014", "D1", 400.0, "US Dollar", 400.0, "US Dollar", "Bitcoin", 1),
    # Yuan -> US Dollar at 1.0 so every currency has a conversion path; without
    # a cross-currency pair the FX solve cannot place Yuan at all.
    ("2022/09/03 00:00", "015", "A4", "016", "E1", 500.0, "US Dollar", 500.0, "Yuan", "ACH", 0),
    ("2022/09/03 01:00", "010", "B1", "016", "E1", 600.0, "US Dollar", 600.0, "US Dollar", "Cheque", 1),
    ("2022/09/03 02:00", "016", "E1", "016", "E1", 50.0, "US Dollar", 50.0, "US Dollar", "Reinvestment", 0),
    ("2022/09/03 03:00", "017", "A5", "018", "F1", 700.0, "US Dollar", 700.0, "US Dollar", "Wire", 0),
]

COLUMNS = ["Timestamp", "From Bank", "Account", "To Bank", "Account",
           "Amount Received", "Receiving Currency", "Amount Paid",
           "Payment Currency", "Payment Format", "Is Laundering"]


@pytest.fixture()
def csv_path(tmp_path):
    path = tmp_path / "HI-Small_Trans.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(",".join(COLUMNS) + "\n")
        for row in ROWS:
            stream.write(",".join(str(v) for v in row) + "\n")
    return path


@pytest.fixture()
def df(csv_path):
    """Transactions with amounts already in the reference currency.

    build_split_table aggregates `amt_usd`; the synthetic rows are all treated
    as reference-currency so the expected values stay readable.
    """
    frame = load_transactions(csv_path)
    frame["amt_usd"] = frame["amt_paid"]
    return frame


# ── Loading ──────────────────────────────────────────────────────────────────

def test_composite_account_keys_keep_banks_distinct(df):
    # 'A1' at bank 010 and a hypothetical 'A1' elsewhere must not collide.
    assert df["src"].iloc[0] == "010_A1"
    assert df["dst"].iloc[0] == "010_B1"
    assert set(df.columns) >= {"src", "dst", "t", "is_laundering"}


def test_minute_index_starts_at_zero_and_is_monotone_in_time(df):
    assert df["t"].min() == 0
    assert df.loc[df["ts"].idxmax(), "t"] == df["t"].max()
    # 2022/09/02 00:00 is 24h after the first transaction
    assert int(df.loc[df["ts"] == pd.Timestamp("2022-09-02 00:00"), "t"].iloc[0]) == 1440


# ── Boundaries ───────────────────────────────────────────────────────────────

def test_boundaries_cut_transaction_volume_not_wall_clock(df):
    bounds = window_boundaries(df, train_frac=0.70, val_frac=0.15)
    assert bounds["train"] < bounds["val"] < bounds["test"]
    order = np.sort(df["t"].to_numpy())
    assert bounds["train"] == order[int(0.70 * len(order))]
    assert bounds["test"] == order[-1]


def test_degenerate_fractions_are_rejected(df):
    with pytest.raises(ValueError, match="Bad fractions"):
        window_boundaries(df, train_frac=0.9, val_frac=0.2)


# ── Window instances ─────────────────────────────────────────────────────────

def test_windows_partition_transactions_exactly(df):
    bounds = window_boundaries(df)
    tables = {s: build_split_table(df, s, bounds) for s in ("train", "val", "test")}
    # every labeled account received in its own window, and the per-window
    # in_txn_count totals must add up to the full transaction count
    total_in = sum(int(t["in_txn_count"].sum()) for t in tables.values())
    assert total_in == len(df)


def test_label_is_per_window_not_per_account(df):
    bounds = window_boundaries(df)
    tables = {s: build_split_table(df, s, bounds) for s in ("train", "val", "test")}
    for split, table in tables.items():
        window = df[(df["t"] <= bounds[split]) &
                    (df["t"] > (0 if split == "train" else
                                bounds["train"] if split == "val" else bounds["val"]))]
        if split == "train":
            window = df[df["t"] <= bounds["train"]]
        expected = set(window.loc[window["is_laundering"] == 1, "dst"])
        actual = set(table.index[table["is_fraud_receiver"] == 1])
        assert actual == expected, split


def test_population_is_receivers_only(df):
    """A pure sender cannot be positive under a receiver-side label, so it is
    not an instance — mirrors PaySim's receiver account universe."""
    bounds = window_boundaries(df)
    table = build_split_table(df, "train", bounds)
    window = df[df["t"] <= bounds["train"]]
    assert set(table.index) == set(window["dst"])
    # A5 only ever sends
    assert not any(idx.endswith("_A5") for idx in table.index)


def test_window_end_is_constant_within_a_split(df):
    bounds = window_boundaries(df)
    for split in ("train", "val", "test"):
        table = build_split_table(df, split, bounds)
        assert table["window_end"].nunique() == 1
        assert int(table["window_end"].iloc[0]) == bounds[split]


def test_rows_are_sorted_by_account_id_deterministically(df):
    bounds = window_boundaries(df)
    table = build_split_table(df, "train", bounds)
    assert list(table.index) == sorted(table.index)
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    again = build_split_table(shuffled, "train", bounds)
    pd.testing.assert_frame_equal(table, again)


def test_aggregates_combine_both_directions(df):
    bounds = window_boundaries(df)
    table = build_split_table(df, "train", bounds)
    # The train window is t <= 2940 (70% of 10 transactions), so B1 receives
    # 2 (from A1, A2) and sends 2 (to C1 and to E1).
    b1 = table.loc["010_B1"]
    assert b1["in_txn_count"] == 2
    assert b1["in_unique_senders"] == 2
    assert b1["out_txn_count"] == 2
    assert b1["out_unique_receivers"] == 2
    assert b1["txn_count"] == 4
    assert b1["total_volume"] == pytest.approx(100.0 + 200.0 + 150.0 + 600.0)


# ── End-to-end build ─────────────────────────────────────────────────────────

def test_build_writes_parquets_and_config(tmp_path, csv_path):
    out = tmp_path / "processed"
    tables = build(output_dir=out, trans_path=csv_path, fx_min_observations=1)
    for split in ("train", "val", "test"):
        assert (out / f"{split}_accounts.parquet").is_file()
    config = json.loads((out / "split_config.json").read_text())
    assert config["design"] == "window_instance"
    assert set(config["window_ends_t"]) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        assert config["splits"][split]["n_accounts"] == len(tables[split])
        assert len(config["splits"][split]["file_sha256"]) == 64


def test_build_refuses_to_clobber_without_overwrite(tmp_path, csv_path):
    out = tmp_path / "processed"
    build(output_dir=out, trans_path=csv_path, fx_min_observations=1)
    with pytest.raises(FileExistsError, match="already exists"):
        build(output_dir=out, trans_path=csv_path, fx_min_observations=1)
    build(output_dir=out, trans_path=csv_path, overwrite=True, fx_min_observations=1)


def test_written_split_drives_graph_boundaries(tmp_path, csv_path):
    """The canonical tables must be readable by the graph builder, with the
    window_end column supplying the snapshot boundaries."""
    out = tmp_path / "processed"
    build(output_dir=out, trans_path=csv_path, fx_min_observations=1)
    tables = {s: pd.read_parquet(out / f"{s}_accounts.parquet")
              for s in ("train", "val", "test")}
    bounds = split_boundaries(tables)
    assert bounds["train"] < bounds["val"] <= bounds["test"]


# ── Adapter ──────────────────────────────────────────────────────────────────

def test_adapter_converts_amounts_to_the_reference_currency(csv_path):
    """Node features SUM amounts, so raw multi-currency amounts would add yen
    to bitcoin. The adapter must convert before anything aggregates."""
    rates = {"US Dollar": 1.0, "Euro": 2.0, "Yuan": 0.5}
    table = load_ibm_aml_edges(csv_path, rates=rates)
    raw = pd.read_csv(csv_path)
    paid = raw["Amount Paid"].to_numpy(float)
    currency = raw["Payment Currency"].astype(str).to_numpy()
    expected = paid * np.array([rates[c] for c in currency])
    assert np.allclose(table.frame["amount"].to_numpy(), expected)
    # a Euro row really is scaled, not passed through
    euro = currency == "Euro"
    assert euro.any()
    assert not np.allclose(table.frame["amount"].to_numpy()[euro], paid[euro])


def test_adapter_rejects_a_currency_it_has_no_rate_for(csv_path):
    with pytest.raises(ValueError, match="No FX rate"):
        load_ibm_aml_edges(csv_path, rates={"US Dollar": 1.0})


def test_ibm_adapter_declares_expected_feature_roles(csv_path):
    table = load_ibm_aml_edges(csv_path, rates={"US Dollar": 1.0, "Euro": 1.0,
                                                "Yuan": 1.0})
    assert table.numeric_cols == ("amount",)
    assert table.cyclical_cols == {"hour": 24, "dow": 7}
    assert table.categorical_cols == ("fmt",)
    assert table.binary_cols == ("currency_mismatch", "cross_bank")
    frame = table.frame
    assert frame["t"].min() == 0
    # row 3 pays Euro, receives US Dollar -> mismatch; banks 013 vs 012 -> cross
    assert frame["currency_mismatch"].iloc[3] == 1.0
    assert frame["cross_bank"].iloc[3] == 1.0
    # row 0 is same-bank, same-currency
    assert frame["currency_mismatch"].iloc[0] == 0.0
    assert frame["cross_bank"].iloc[0] == 0.0
    assert frame["hour"].iloc[1] == 1
