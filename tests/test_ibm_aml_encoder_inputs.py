"""Tests for the IBM-AML encoder inputs: token sequences (semantic) and
numeric sequences (temporal + tabular baselines).

The properties that matter are the leakage rules — thresholds and scalers
fitted on train only, history bounded by the instance's own window end — and
that the numeric cache keeps the layout the existing PaySim pipelines read.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.ibm_aml import segmentation as segm
from src.ibm_aml import sequences as seq
from src.ibm_aml import tokenizer as tok


# ── Synthetic transactions ───────────────────────────────────────────────────

def _txns() -> pd.DataFrame:
    """Nine transactions over three windows (ends t=120, 240, 400).

    B1 both receives and sends; E1 self-transacts; row 3 converts currency
    across banks.
    """
    rows = [
        # ts, src, dst, paid, recv, cur_p, cur_r, fmt, from_bank, to_bank, t, lbl
        ("2022-09-01 00:00", "A1", "B1", 100.0, 100.0, "US Dollar", "US Dollar", "Cheque", "010", "011", 0, 0),
        ("2022-09-01 01:00", "A2", "B1", 200.0, 200.0, "Euro", "Euro", "ACH", "012", "011", 60, 0),
        ("2022-09-01 02:00", "B1", "C1", 150.0, 150.0, "US Dollar", "US Dollar", "Wire", "011", "013", 120, 0),
        ("2022-09-01 03:00", "A3", "C1", 900.0, 800.0, "Euro", "US Dollar", "Cash", "014", "013", 180, 1),
        ("2022-09-01 04:00", "A1", "D1", 300.0, 300.0, "US Dollar", "US Dollar", "Bitcoin", "010", "015", 240, 0),
        ("2022-09-01 05:00", "A2", "D1", 400.0, 400.0, "US Dollar", "US Dollar", "Credit Card", "012", "015", 300, 1),
        ("2022-09-01 06:00", "E1", "E1", 50.0, 50.0, "US Dollar", "US Dollar", "Reinvestment", "016", "016", 330, 0),
        ("2022-09-01 07:00", "A4", "E1", 500.0, 500.0, "Yuan", "Yuan", "ACH", "017", "016", 360, 0),
        ("2022-09-01 08:00", "A5", "F1", 700.0, 700.0, "US Dollar", "US Dollar", "Wire", "018", "019", 400, 0),
    ]
    df = pd.DataFrame(rows, columns=[
        "ts", "src", "dst", "amt_paid", "amt_recv", "curr_paid", "curr_recv",
        "fmt", "from_bank", "to_bank", "t", "is_laundering"])
    df["ts"] = pd.to_datetime(df["ts"])
    df["t"] = df["t"].astype(np.int64)
    # Amounts reach the tokenizer and the sequence builder already converted to
    # the reference currency; the synthetic rows use a 1.0 Euro rate for clarity.
    df["amt_usd"] = df["amt_paid"]
    return df


WINDOW_ENDS = {"train": 120, "val": 240, "test": 400}


def _split_tables(df: pd.DataFrame) -> dict:
    tables = {}
    for split, end in WINDOW_ENDS.items():
        lo = 0 if split == "train" else (120 if split == "val" else 240)
        window = df[(df["t"] <= end) & ((df["t"] > lo) | (split == "train"))]
        agg = window.groupby("dst").agg(is_fraud_receiver=("is_laundering", "max"))
        agg["window_end"] = np.int64(end)
        agg["txn_count"] = window.groupby("dst").size()
        agg.index.name = "account_id"
        tables[split] = agg.sort_index()
    return tables


@pytest.fixture()
def df():
    return _txns()


@pytest.fixture()
def tables(df):
    return _split_tables(df)


# ── Vocabulary ───────────────────────────────────────────────────────────────

def test_vocabulary_is_unique_and_sized_as_documented():
    assert len(tok.VOCAB) == len(set(tok.VOCAB)) == 36
    assert tok.TOKENS_PER_TXN == 9


def test_no_balance_tokens_survive_from_paysim():
    """IBM-AML has no balance columns; inventing BAL_* tokens would be a lie."""
    assert not [t for t in tok.VOCAB if t.startswith("BAL_")]


def test_every_payment_format_has_a_token(df):
    mapped = tok._format_token(df["fmt"])
    assert set(mapped) <= set(tok.FORMAT_TOKENS)
    assert "FMT_CREDIT_CARD" in set(mapped)


def test_unknown_payment_format_is_rejected():
    with pytest.raises(ValueError, match="Unknown payment formats"):
        tok._format_token(pd.Series(["Carrier Pigeon"]))


# ── Tokenizer fitting and leakage ────────────────────────────────────────────

def test_thresholds_are_fitted_on_the_train_window_only(df):
    train = df[df["t"] <= WINDOW_ENDS["train"]]
    cfg = tok.fit_tokenizer(train)
    assert cfg["fitted_on_n_transactions"] == len(train)
    # Train window amounts are 100/200/150; nothing from the 900 or 700 rows.
    assert max(cfg["amount_thresholds"]) <= 200.0


def test_recent_frequency_counts_prior_txns_to_same_receiver(df):
    counts = tok.recent_frequencies(df, lookback=10_000)
    by_row = dict(zip(df.index, counts))
    # B1 receives at t=0 (0 priors) then t=60 (1 prior)
    assert by_row[0] == 0
    assert by_row[1] == 1
    # D1 receives at t=240 (0 priors) then t=300 (1 prior)
    assert by_row[4] == 0
    assert by_row[5] == 1


def test_recent_frequency_respects_the_lookback(df):
    # D1's two receipts are 60 minutes apart; a 30-minute window sees no prior.
    counts = tok.recent_frequencies(df, lookback=30)
    assert counts[5] == 0


# ── Token sequences ──────────────────────────────────────────────────────────

def test_sequence_shape_and_framing(df, tables):
    cfg = tok.fit_tokenizer(df[df["t"] <= WINDOW_ENDS["train"]])
    tokenized = tok.tokenize_transactions(df, cfg)
    ids = tables["train"].index.tolist()
    segments = {a: "SEG_REGULAR" for a in ids}
    built = tok.build_sequences(tokenized, ids, segments, WINDOW_ENDS["train"])

    for account, sequence in built.items():
        assert sequence[0] == "[CLS]" and sequence[1] == "[ACCT]"
        assert sequence[2] in tok.SEGMENT_TOKENS
        assert sequence[-1] == "[SEP]"
        assert (len(sequence) - 4) % tok.TOKENS_PER_TXN == 0
        assert set(sequence) <= set(tok.VOCAB)


def test_sequences_include_both_directions(df, tables):
    """B1 receives twice and sends once inside the train window."""
    cfg = tok.fit_tokenizer(df[df["t"] <= WINDOW_ENDS["train"]])
    tokenized = tok.tokenize_transactions(df, cfg)
    built = tok.build_sequences(tokenized, ["B1"], {"B1": "SEG_HEAVY"},
                                WINDOW_ENDS["train"])
    sequence = built["B1"]
    assert sequence.count("ROLE_RECEIVED") == 2
    assert sequence.count("ROLE_SENT") == 1
    assert len(sequence) == 4 + 3 * tok.TOKENS_PER_TXN


def test_history_stops_at_the_window_end(df, tables):
    """A1 sends at t=0 and t=240; the train window must only see the first."""
    cfg = tok.fit_tokenizer(df[df["t"] <= WINDOW_ENDS["train"]])
    tokenized = tok.tokenize_transactions(df, cfg)
    train_seq = tok.build_sequences(tokenized, ["A1"], {}, WINDOW_ENDS["train"])["A1"]
    test_seq = tok.build_sequences(tokenized, ["A1"], {}, WINDOW_ENDS["test"])["A1"]
    assert train_seq.count("[TXN]") == 1
    assert test_seq.count("[TXN]") == 2


def test_recency_truncation_keeps_the_most_recent(df):
    cfg = tok.fit_tokenizer(df)
    tokenized = tok.tokenize_transactions(df, cfg)
    built = tok.build_sequences(tokenized, ["B1"], {}, WINDOW_ENDS["test"],
                                max_transactions=2)
    assert built["B1"].count("[TXN]") == 2
    # the dropped transaction is the oldest (the Cheque at t=0)
    assert "FMT_CHEQUE" not in built["B1"]


def test_account_with_no_history_is_an_error(df):
    cfg = tok.fit_tokenizer(df)
    tokenized = tok.tokenize_transactions(df, cfg)
    with pytest.raises(ValueError, match="no transactions"):
        tok.build_sequences(tokenized, ["NOBODY"], {}, WINDOW_ENDS["test"])


def test_currency_and_bank_tokens_track_the_data(df):
    cfg = tok.fit_tokenizer(df)
    tokenized = tok.tokenize_transactions(df, cfg)
    # row 3: Euro paid, US Dollar received, banks 014 -> 013
    assert tokenized.loc[3, "tok_cur"] == "CUR_MISMATCH"
    assert tokenized.loc[3, "tok_bank"] == "BANK_CROSS"
    # row 6: E1 -> E1, same bank, same currency
    assert tokenized.loc[6, "tok_cur"] == "CUR_SAME"
    assert tokenized.loc[6, "tok_bank"] == "BANK_SAME"


# ── Segmentation ─────────────────────────────────────────────────────────────

def _accounts(n: int, window_minutes: float, seed: int = 0) -> pd.DataFrame:
    """Accounts with identical *behaviour* observed over a given window length."""
    rng = np.random.default_rng(seed)
    per_day = rng.gamma(2.0, 1.5, size=n)
    days = window_minutes / 1440.0
    count = np.maximum(1, (per_day * days).round()).astype(int)
    mean_amount = rng.lognormal(7.0, 1.2, size=n)
    return pd.DataFrame({
        "txn_count": count,
        "total_volume": count * mean_amount,
        "active_duration": window_minutes * rng.uniform(0.3, 1.0, size=n),
        "in_unique_senders": np.maximum(1, (count * 0.4).astype(int)),
        "out_unique_receivers": np.maximum(1, (count * 0.3).astype(int)),
    }, index=[f"acct_{i}" for i in range(n)])


def test_per_transaction_features_are_exactly_window_invariant():
    """mean_amount and counterparty_ratio are per-transaction ratios, so the
    same behaviour observed over a 6x longer window scores identically.

    txns_per_day is deliberately excluded: its `+1 day` denominator smooths
    single-transaction accounts away from a divide-by-zero, which makes it
    only approximately scale-free at very short windows. On the real split its
    medians still track closely (train 2.24, val 2.99, test 2.65).
    """
    short = _accounts(4000, window_minutes=2181, seed=1)
    long = _accounts(4000, window_minutes=13742, seed=1)
    for column in ("mean_amount", "counterparty_ratio"):
        assert segm.segmentation_features(short)[column].median() == pytest.approx(
            segm.segmentation_features(long)[column].median(), rel=0.10), column


def test_absolute_aggregates_would_have_collapsed():
    """Documents the failure being avoided: scoring raw txn_count against
    train-fitted thresholds sends a shorter window almost entirely to one
    segment, which is what happened on the real split (val/test 0% SEG_HEAVY)."""
    train = _accounts(6000, window_minutes=9535, seed=2)
    short = _accounts(6000, window_minutes=2181, seed=3)
    threshold = np.quantile(train["txn_count"], 0.75)
    heavy_share = float((short["txn_count"] > threshold).mean())
    assert heavy_share < 0.02, heavy_share

    # the ratio-based scheme keeps that same window populated
    config = segm.fit(train)
    share = segm.assign(short, config).value_counts(normalize=True)
    assert share.get("SEG_HEAVY", 0.0) > 0.01


def test_no_segment_collapses_across_differently_sized_windows():
    """Regression for the failure this module exists to fix: with the raw
    absolute aggregates, val and test came out 0% SEG_HEAVY."""
    train = _accounts(6000, window_minutes=9535, seed=2)
    config = segm.fit(train)
    for name, window in (("val", 2181), ("test", 13742)):
        share = segm.assign(_accounts(6000, window_minutes=window, seed=3), config) \
            .value_counts(normalize=True)
        for segment in segm.SEGMENT_NAMES:
            assert share.get(segment, 0.0) > 0.01, (name, segment, share.to_dict())


def test_fit_uses_train_statistics_only_and_is_reproducible():
    train = _accounts(3000, window_minutes=9535, seed=4)
    config = segm.fit(train)
    assert config["fitted_on_n_accounts"] == 3000
    assert set(config["feature_stats"]) == set(segm.FEATURE_NAMES)
    lower, upper = config["score_thresholds"]
    assert lower < upper
    again = segm.fit(train)
    assert again["score_thresholds"] == config["score_thresholds"]


def test_assign_is_indexed_like_the_input_and_uses_known_labels():
    train = _accounts(2000, window_minutes=9535, seed=5)
    config = segm.fit(train)
    assigned = segm.assign(train, config)
    assert list(assigned.index) == list(train.index)
    assert set(assigned.unique()) <= set(segm.SEGMENT_NAMES)


def test_assign_all_keeps_splits_separate():
    """Regression for a shipped leakage bug: merging the three assignments into
    one dict let a later window overwrite an earlier one, and 25.25% of train /
    32.50% of val token sequences carried a future window's segment."""
    train = _accounts(2000, window_minutes=9535, seed=6)
    # the same accounts recur in a later, much shorter window
    later = _accounts(2000, window_minutes=2181, seed=7)
    later.index = train.index
    config = segm.fit(train)

    per_split = segm.assign_all({"train": train, "test": later}, config)
    assert set(per_split) == {"train", "test"}
    assert per_split["train"] == segm.assign(train, config).to_dict()
    assert per_split["test"] == segm.assign(later, config).to_dict()

    # the two windows really do disagree, so a merged dict would corrupt train
    differing = sum(1 for a in train.index
                    if per_split["train"][a] != per_split["test"][a])
    assert differing > 0

    merged = {}
    for split in ("train", "test"):
        merged.update(per_split[split])
    assert merged != per_split["train"]


def test_missing_columns_are_rejected():
    with pytest.raises(ValueError, match="missing columns"):
        segm.segmentation_features(pd.DataFrame({"txn_count": [1, 2]}))


# ── Numeric sequences ────────────────────────────────────────────────────────

def test_feature_dimension_matches_names():
    # 9 scalars + 7 payment formats + 15 currencies
    assert seq.FEATURE_DIM == len(seq.FEATURE_NAMES) == 31
    assert len(seq.CURRENCY_FEATURES) == 15
    assert set(seq.BINARY_FEATURES) <= set(seq.FEATURE_NAMES)
    # the dead feature must not come back: paid-minus-received is identically
    # zero within a currency and pure FX across currencies
    assert "log_conversion_gap" not in seq.FEATURE_NAMES
    assert "log_amount_usd" in seq.FEATURE_NAMES


def test_transaction_features_are_computed_correctly(df):
    feats = seq.transaction_features(df, window_end=400)
    assert feats.columns[0] == "log_amount_usd"
    # row 3 converts currency across banks
    assert feats.loc[3, "currency_mismatch"] == 1.0
    assert feats.loc[3, "cross_bank"] == 1.0
    # row 6 is a self-transaction
    assert feats.loc[6, "self_loop"] == 1.0
    assert feats.loc[6, "fmt_reinvestment"] == 1.0
    # currency identity is one-hot and mutually exclusive
    currency_block = feats[seq.CURRENCY_FEATURES].to_numpy()
    assert set(np.unique(currency_block)) <= {0.0, 1.0}
    assert (currency_block.sum(axis=1) == 1.0).all()
    assert feats.loc[0, "cur_us_dollar"] == 1.0
    assert feats.loc[1, "cur_euro"] == 1.0


def test_unconverted_amounts_are_rejected(df):
    with pytest.raises(ValueError, match="amt_usd"):
        seq.transaction_features(df.drop(columns=["amt_usd"]), window_end=400)


def test_sequences_are_padded_and_lengths_recorded(df, tables):
    data, scaler = seq.build_all(df, tables)
    for split, sd in data.items():
        n = len(sd.account_ids)
        assert sd.sequences.shape == (n, seq.MAX_TRANSACTIONS, seq.FEATURE_DIM)
        assert sd.lengths.shape == (n,) and sd.labels.shape == (n,)
        assert (sd.lengths >= 1).all()
        # everything past the recorded length must be exactly zero
        for row, length in enumerate(sd.lengths):
            assert not sd.sequences[row, length:].any(), (split, row)


def test_scaler_is_fitted_on_train_only_and_spares_binary_features(df, tables):
    data, scaler = seq.build_all(df, tables)
    binary_idx = [seq.FEATURE_NAMES.index(n) for n in seq.BINARY_FEATURES]
    assert np.allclose(scaler.mean[binary_idx], 0.0)
    assert np.allclose(scaler.std[binary_idx], 1.0)
    # a continuous feature does get centred
    amount_idx = seq.FEATURE_NAMES.index("log_amount_usd")
    assert scaler.mean[amount_idx] != 0.0


def test_scaled_continuous_features_are_actually_centred():
    """Regression: fitting the mean with a float32 accumulator over millions of
    rows left day_of_week 0.018 off centre. The fit must accumulate in float64."""
    rng = np.random.default_rng(0)
    n, max_len = 4000, seq.MAX_TRANSACTIONS
    sequences = np.zeros((n, max_len, seq.FEATURE_DIM), dtype=np.float32)
    lengths = np.full(n, max_len, dtype=np.int64)
    idx = seq.FEATURE_NAMES.index("day_of_week")
    # the real feature: a handful of discrete levels with a large offset
    sequences[..., idx] = rng.integers(0, 7, size=(n, max_len)).astype(np.float32) / 7.0
    amount = seq.FEATURE_NAMES.index("log_amount_usd")
    sequences[..., amount] = rng.normal(12.0, 2.0, size=(n, max_len)).astype(np.float32)

    scaler = seq.PerFeatureScaler.fit(sequences, lengths)
    scaled = scaler.transform(sequences, lengths)
    valid = scaled[np.arange(max_len)[None, :] < lengths[:, None]]
    assert abs(float(valid[:, idx].mean())) < 1e-4
    assert abs(float(valid[:, amount].mean())) < 1e-4
    assert abs(float(valid[:, idx].std()) - 1.0) < 1e-3


def test_binary_features_survive_scaling_as_zero_or_one(df, tables):
    data, _ = seq.build_all(df, tables)
    idx = seq.FEATURE_NAMES.index("cross_bank")
    values = data["test"].sequences[..., idx]
    assert set(np.unique(values)) <= {0.0, 1.0}


def test_self_transaction_is_one_event_not_two(df, tables):
    """Regression: a self-transaction used to be emitted twice (ROLE_RECEIVED
    and ROLE_SENT), burning two history slots on one transaction and
    disagreeing with the graph, which holds it as a single edge. It affected
    87.5% of real train instances. E1 self-transacts at t=330."""
    feats = seq.transaction_features(df, window_end=400)
    built = seq.build_split_sequences(df, feats, ["E1"], {"E1": 0}, 400)
    # E1's history at t<=400: self-transaction (t=330) + receipt from A4 (t=360)
    assert int(built.lengths[0]) == 2
    self_idx = seq.FEATURE_NAMES.index("self_loop")
    flags = built.sequences[0, :2, self_idx]
    assert sorted(flags) == [0.0, 1.0]

    cfg = tok.fit_tokenizer(df)
    tokenized = tok.tokenize_transactions(df, cfg)
    sequence = tok.build_sequences(tokenized, ["E1"], {}, 400)["E1"]
    assert sequence.count("[TXN]") == 2
    assert sequence.count("ROLE_SENT") == 0      # the self row is not duplicated


def test_direction_flag_is_set_for_both_sides(df, tables):
    """B1 receives at t=0 and t=60 and sends at t=120, all inside the train
    window, so its train instance carries both directions."""
    data, _ = seq.build_all(df, tables)
    idx = seq.FEATURE_NAMES.index("direction_is_receive")
    row = data["train"].account_ids.index("B1")
    length = data["train"].lengths[row]
    flags = data["train"].sequences[row, :length, idx]
    assert length == 3
    assert sorted(np.unique(flags)) == [0.0, 1.0]


def test_history_is_bounded_by_the_window_end(df, tables):
    """A1 transacts at t=0 and t=240, so its train instance sees one event and
    its test instance two. (A1 is not a labelled receiver, so query directly.)"""
    feats = seq.transaction_features(df, 400)
    labels = {"A1": 0}
    train = seq.build_split_sequences(df, feats, ["A1"], labels, WINDOW_ENDS["train"])
    test = seq.build_split_sequences(df, feats, ["A1"], labels, WINDOW_ENDS["test"])
    assert int(train.lengths[0]) == 1
    assert int(test.lengths[0]) == 2


def test_labels_align_with_the_split_table(df, tables):
    data, _ = seq.build_all(df, tables)
    for split, sd in data.items():
        expected = tables[split]["is_fraud_receiver"]
        for account, label in zip(sd.account_ids, sd.labels):
            assert float(expected.loc[account]) == label, (split, account)


# ── Cache layout ─────────────────────────────────────────────────────────────

def test_cache_round_trips_and_matches_the_paysim_layout(tmp_path, df, tables):
    data, scaler = seq.build_all(df, tables)
    seq.save_cache(data, scaler, tmp_path)

    for split in ("train", "val", "test"):
        assert (tmp_path / f"{split}_sequences.npz").is_file()
        assert (tmp_path / f"{split}_account_ids.json").is_file()
        keys = set(np.load(tmp_path / f"{split}_sequences.npz").files)
        assert keys == {"sequences", "lengths", "labels"}
    assert (tmp_path / "scaler.npz").is_file()

    meta = json.loads((tmp_path / "feature_names.json").read_text())
    assert meta["feature_dim"] == seq.FEATURE_DIM
    assert meta["feature_names"] == seq.FEATURE_NAMES
    assert meta["design"] == "window_instance"

    reloaded, _ = seq.load_cache(tmp_path)
    for split in ("train", "val", "test"):
        assert np.array_equal(reloaded[split].sequences, data[split].sequences)
        assert reloaded[split].account_ids == data[split].account_ids


def test_build_is_deterministic(df, tables):
    a, _ = seq.build_all(df, tables)
    b, _ = seq.build_all(df, tables)
    for split in ("train", "val", "test"):
        assert a[split].account_ids == b[split].account_ids
        assert np.array_equal(a[split].sequences, b[split].sequences)
