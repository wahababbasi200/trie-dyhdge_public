"""SAML-D raw conversion and study inputs on a tiny synthetic file: periods, samples, labels, the
matched S/T events, window limits, one-hop features and the typology guard."""
import json

import numpy as np
import pandas as pd
import pytest

from saml_d_synthetic import make_inputs, raw_frame
from src.saml_d import inputs as inp
from src.saml_d import raw


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return make_inputs(tmp_path_factory.mktemp("saml_d"))


def test_convert_codes_fields_and_refuses_unordered_rows():
    frame = raw_frame(200)
    table, accounts, names = raw.convert_frame(frame)
    assert len(accounts) == len(set(frame.Sender_account) | set(frame.Receiver_account))
    assert (accounts[table["src"]] == frame["Sender_account"].to_numpy()).all()
    assert names["payment_type"] == list(raw.PAYMENT_TYPES)
    assert (table["cross"] == (frame.Sender_bank_location != frame.Receiver_bank_location)).all()
    assert (table["ccy_diff"] == (frame.Payment_currency != frame.Received_currency)).all()
    with pytest.raises(ValueError, match="time order"):
        raw.convert_frame(frame.iloc[::-1].reset_index(drop=True))


def test_periods_have_equal_counts_and_a_boundary_second_goes_later():
    ts = np.arange(100)
    bounds, period = inp.period_bounds(ts)
    assert np.bincount(period).tolist() == [20] * 5 and bounds.tolist() == [20, 40, 60, 80]
    ts = np.r_[np.zeros(30), np.arange(1, 71)]                # 30 rows share the boundary second (row 20)
    _, period = inp.period_bounds(ts)
    assert (period[:30] == 1).all()                            # all go to the later period


def test_samples_labels_and_window_follow_the_registered_rules(built):
    frame, data, out = built
    table = pd.read_parquet(data / "transactions.parquet")
    _, period = inp.period_bounds(table["ts"].to_numpy())
    samples = pd.read_parquet(out / "samples.parquet")
    agg = pd.read_parquet(out / "aggregates.parquet").set_index("sample_id")
    assert set(samples.groupby("split")["period"].unique().map(tuple)) == {(1, 2), (3,), (4,)}
    for k in (1, 2, 3, 4):
        now = table[period == k]
        mine = samples[samples.period == k]
        assert set(mine["account"]) == set(now["src"]) | set(now["dst"])
        bad = now[now.label == 1]
        assert set(mine.loc[mine.label == 1, "account"]) == set(bad["src"]) | set(bad["dst"])
        win = table[(period == k - 1) | (period == k)]
        for _, s in mine.head(15).iterrows():
            events = int(((win.src == s.account) | (win.dst == s.account)).sum())
            assert agg.loc[s.sample_id, "n"] == events            # the window, nothing older
            assert agg.loc[s.sample_id, "w30_n"] == min(events, inp.MAX_EVENTS)
            assert agg.loc[s.sample_id, "n_now"] == int(((now.src == s.account) | (now.dst == s.account)).sum())
    for split in inp.SPLITS:
        labels = samples[samples.split == split]["label"]
        assert 0 < labels.sum() < len(labels)


def test_semantic_and_temporal_read_the_same_events(built):
    _, _, out = built
    now_col = inp.FEATURE_NAMES.index("in_label_period")
    for split in inp.SPLITS:
        seq = np.load(out / "temporal" / f"{split}_sequences.npz")
        tok = pd.read_parquet(out / "semantic" / f"{split}_tokenized.parquet")
        assert np.array_equal(seq["account_ids"], tok["account_id"].to_numpy())
        assert np.array_equal(seq["labels"].astype(np.int8), tok["label"].to_numpy())
        for i in range(len(tok)):
            words = tok["tokens"].iloc[i].split()
            n = int(seq["lengths"][i])
            assert words.count("[TXN]") == n and words.count(inp.NOW_TOKEN) == 1
            flags = seq["sequences"][i, :n, now_col]
            # history events come first, then the label period; the marker sits before the first of those
            first_now = int(np.argmax(flags == 1))
            assert flags[first_now:].all() and not flags[:first_now].any()
            assert words[:words.index(inp.NOW_TOKEN)].count("[TXN]") == first_now
            assert set(words) <= set(inp.VOCAB)


def test_typology_never_reaches_a_model_input(built):
    _, _, out = built
    agg = pd.read_parquet(out / "aggregates.parquet")
    inp.check_no_label_leak(agg.columns)
    vocab = json.loads((out / "semantic" / "tokenizer_config.json").read_text())["vocab"]
    assert not any("fan_out" in v.lower() or "behavioural" in v.lower() for v in vocab)
    assert "typology" not in pd.read_parquet(out / "samples.parquet").columns
    with pytest.raises(ValueError, match="Typology"):
        inp.check_no_label_leak(["n", "Laundering_type"])
    ty = pd.read_parquet(out / "typology.parquet")
    assert (ty.loc[ty.label == 1, "typology"] != "").all() and (ty.loc[ty.label == 0, "typology"] == "").all()


def test_hop_features_describe_counterparties():
    w = pd.DataFrame({"src": [0, 0, 1, 2, 2], "dst": [1, 2, 3, 3, 3]})
    f = inp.hop_features(w, np.array([3]), num_accounts=4)
    # account 3 is paid by 1 (1 tx out, 1 receiver) and 2 (2 tx out, 1 receiver)
    assert f.loc[3, "hop_in_n_out_mean"] == pytest.approx((np.log1p(1) + np.log1p(2)) / 2)
    assert f.loc[3, "hop_in_n_out_max"] == pytest.approx(np.log1p(2))
    assert f.loc[3, "hop_in_ncp_out_max"] == pytest.approx(np.log1p(1))
    assert f.loc[3, "hop_out_n_in_mean"] == 0.0                    # it pays nobody


def test_build_refuses_to_overwrite_and_verify_detects_a_change(built, tmp_path):
    _, data, out = built
    with pytest.raises(FileExistsError):
        inp.build(data=data, out=out)
    inp.verify(out)
    copy = tmp_path / "v1"
    import shutil
    shutil.copytree(out, copy)
    (copy / "samples.parquet").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="changed"):
        inp.verify(copy)
