"""Corrected-window input builder: window cuts, labels, and unchanged inputs.

The evaluation relies on two properties tested here on synthetic data: the
corrected window drops only transactions after its end, and an account with
no later activity gets byte-identical inputs in both windows, which is what
lets the evaluator compare it against the original exported predictions.
"""
import numpy as np
import pandas as pd
import pytest

from src.ibm_aml import eval_inputs
from src.ibm_aml import segmentation as segm
from src.ibm_aml import sequences as seq
from src.ibm_aml import tokenizer as tok
from src.ibm_aml.preprocessing import build_split_table
from src.structural_encoder.data.graph_builder import (
    EdgeTable, FeatureSpec, build_snapshot, fit_categories)

BOUNDS = {"train": 100, "val": 200, "test": 400}
END = 300


def _transactions():
    # t, src, dst, fmt, laundering, from_bank, to_bank, paid currency, received currency, amount
    rows = [
        (10, "A1", "R4", "Cheque", 0, "001", "002", "US Dollar", "US Dollar", 120.0),
        (50, "A2", "R1", "ACH", 0, "003", "004", "US Dollar", "US Dollar", 80.0),
        (80, "R1", "A1", "Wire", 0, "004", "001", "Euro", "US Dollar", 300.0),
        (120, "A1", "R2", "Cash", 0, "001", "005", "US Dollar", "US Dollar", 40.0),
        (150, "A3", "R1", "Cheque", 0, "006", "004", "US Dollar", "US Dollar", 900.0),
        (210, "A1", "R4", "ACH", 0, "001", "002", "US Dollar", "US Dollar", 75.0),
        (220, "A2", "S1", "Cheque", 0, "003", "007", "US Dollar", "US Dollar", 60.0),
        (230, "S1", "A4", "Wire", 1, "007", "008", "US Dollar", "US Dollar", 5000.0),
        (250, "A5", "R1", "Bitcoin", 1, "009", "004", "Bitcoin", "Bitcoin", 7000.0),
        (260, "A2", "R2", "Credit Card", 0, "003", "005", "US Dollar", "US Dollar", 30.0),
        (290, "E1", "E1", "Reinvestment", 0, "010", "010", "US Dollar", "US Dollar", 15.0),
        (350, "A6", "R2", "ACH", 1, "011", "005", "US Dollar", "US Dollar", 6000.0),
        (380, "A6", "R3", "Wire", 1, "011", "012", "US Dollar", "US Dollar", 6500.0),
    ]
    df = pd.DataFrame(rows, columns=["t", "src", "dst", "fmt", "is_laundering", "from_bank",
                                     "to_bank", "curr_paid", "curr_recv", "amt_paid"])
    df["t"] = df["t"].astype(np.int64)
    df["ts"] = pd.Timestamp("2022-09-01") + pd.to_timedelta(df["t"], unit="m")
    df["amt_usd"] = df["amt_paid"]
    df["is_laundering"] = df["is_laundering"].astype(np.int8)
    return df


@pytest.fixture()
def df():
    return _transactions()


SEG_CONFIG = {"feature_names": segm.FEATURE_NAMES,
              "feature_stats": {name: {"min": 0.0, "max": 10.0} for name in segm.FEATURE_NAMES},
              "score_thresholds": [0.4, 1.0]}


def test_window_cut_drops_only_later_receipts(df):
    full = eval_inputs.window_table(df, BOUNDS, BOUNDS["test"])
    cut = eval_inputs.window_table(df, BOUNDS, END)
    assert set(full.index) - set(cut.index) == {"R3"}          # tail-only receiver leaves
    assert full.loc["R2", "is_fraud_receiver"] == 1             # laundering receipt in the tail
    assert cut.loc["R2", "is_fraud_receiver"] == 0
    assert cut.loc["R1", "is_fraud_receiver"] == 1
    assert (cut["window_end"] == END).all() and (cut["window_start"] == BOUNDS["val"]).all()
    # The canonical table itself is unchanged by the helper.
    pd.testing.assert_frame_equal(full, build_split_table(df, "test", BOUNDS))


@pytest.mark.parametrize("end", [150, 200, 401])
def test_window_end_must_lie_inside_the_canonical_test_window(df, end):
    with pytest.raises(ValueError):
        eval_inputs.window_table(df, BOUNDS, end)


def test_involvement_label_adds_in_window_laundering_senders(df):
    cut = eval_inputs.window_table(df, BOUNDS, END)
    labels = eval_inputs.label_table(df, cut, BOUNDS["val"], END)
    assert labels.loc["S1"].to_dict() == {"is_fraud_receiver": 0, "sent_laundering": 1,
                                          "is_involved": 1, "last_t": 230}
    assert labels.loc["A4", "is_fraud_receiver"] == 1 and labels.loc["A4", "is_involved"] == 1
    assert labels.loc["R4", "is_involved"] == 0
    # A laundering sender outside the receiver population is not added.
    assert "A5" not in labels.index
    assert labels.index.name == "account_id"


def test_compact_tokens_does_not_change_sequences(df):
    config = tok.fit_tokenizer(df[df["t"] <= BOUNDS["train"]])
    table = eval_inputs.window_table(df, BOUNDS, END)
    plain = tok.tokenize_transactions(df, config)
    compact = eval_inputs.compact_tokens(tok.tokenize_transactions(df, config))
    assert all(isinstance(compact[c].dtype, pd.CategoricalDtype) for c in eval_inputs.TOKEN_COLUMNS)
    pd.testing.assert_frame_equal(eval_inputs.token_frame(plain, table, SEG_CONFIG, END),
                                  eval_inputs.token_frame(compact, table, SEG_CONFIG, END))


def test_accounts_without_later_activity_keep_identical_inputs(df):
    config = tok.fit_tokenizer(df[df["t"] <= BOUNDS["train"]])
    tokenized = eval_inputs.compact_tokens(tok.tokenize_transactions(df, config))
    full_table = eval_inputs.window_table(df, BOUNDS, BOUNDS["test"])
    cut_table = eval_inputs.window_table(df, BOUNDS, END)
    full_tokens = eval_inputs.token_frame(tokenized, full_table, SEG_CONFIG, BOUNDS["test"]).set_index("account_id")
    cut_tokens = eval_inputs.token_frame(tokenized, cut_table, SEG_CONFIG, END).set_index("account_id")
    later = set(df.loc[df["t"] > END, "src"]) | set(df.loc[df["t"] > END, "dst"])
    for account in cut_tokens.index:
        same = cut_tokens.loc[account, "tokens"] == full_tokens.loc[account, "tokens"]
        assert same == (account not in later), account

    # Temporal view: the absolute-time feature keeps the canonical normaliser.
    features = seq.transaction_features(df, BOUNDS["test"])
    train_table = build_split_table(df, "train", BOUNDS)
    train = seq.build_split_sequences(df, features, train_table.index.to_numpy().astype(str),
                                      train_table["is_fraud_receiver"].to_dict(), BOUNDS["train"])
    scaler = seq.PerFeatureScaler.fit(train.sequences, train.lengths)
    full = eval_inputs.sequence_data(df, features, full_table, scaler, BOUNDS["test"])
    cut = eval_inputs.sequence_data(df, features, cut_table, scaler, END)
    position = {a: i for i, a in enumerate(full.account_ids)}
    for i, account in enumerate(cut.account_ids):
        j = position[account]
        same = (cut.lengths[i] == full.lengths[j]
                and np.array_equal(cut.sequences[i], full.sequences[j]))
        assert same == (account not in later), account
    assert np.array_equal(cut.labels, cut_table["is_fraud_receiver"].to_numpy(np.float32))


def test_graph_snapshot_uses_the_window_end_and_train_statistics(df):
    frame = pd.DataFrame({"src": df["src"], "dst": df["dst"], "t": df["t"], "amount": df["amt_usd"],
                          "hour": df["ts"].dt.hour, "dow": df["ts"].dt.dayofweek, "fmt": df["fmt"],
                          "currency_mismatch": (df["curr_paid"] != df["curr_recv"]).astype(float),
                          "cross_bank": (df["from_bank"] != df["to_bank"]).astype(float)})
    edges = EdgeTable(frame=frame, numeric_cols=("amount",), cyclical_cols={"hour": 24, "dow": 7},
                      categorical_cols=("fmt",), binary_cols=("currency_mismatch", "cross_bank"))
    categories = fit_categories(edges, BOUNDS["train"])
    spec = FeatureSpec.fit(build_snapshot(edges, "train", BOUNDS["train"],
                                          build_split_table(df, "train", BOUNDS), categories), categories)
    table = eval_inputs.window_table(df, BOUNDS, END)
    snapshot = eval_inputs.graph_snapshot(edges, categories, spec, table, END)
    assert snapshot.boundary == END
    assert snapshot.edge_index.shape[1] == int((df["t"] <= END).sum())
    assert list(snapshot.labeled_account_ids) == list(table.index)
    assert np.array_equal(snapshot.y.numpy(), table["is_fraud_receiver"].to_numpy(np.float32))


def test_registered_window_ends_where_background_activity_stops():
    window = eval_inputs.WINDOWS["pretail_v1"]
    assert window["end"] == 14399            # 2022-09-10 23:59
    assert 11716 < window["end"] <= 25458    # inside the canonical test window


def test_build_refuses_existing_or_unknown_windows(tmp_path):
    (tmp_path / "pretail_v1").mkdir()
    with pytest.raises(FileExistsError):
        eval_inputs.build("pretail_v1", output_root=tmp_path)
    with pytest.raises(KeyError):
        eval_inputs.build("unregistered", output_root=tmp_path)
