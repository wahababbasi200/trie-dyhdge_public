"""B4E inputs: history cut, event ordering, bins, and S/T reading the same events."""
import numpy as np
import pandas as pd
import pytest

from src.eth_phish import inputs as inp

NAMES = ["0x", "0xa9059cbb", "0x095ea7b3", "0x7ff36ab5", "0xdeadbeef"]


def _tx():
    rows = [  # src, dst, timestamp, block, index, value, method
        (1, 9, 100, 1, 0, 1.0, 0),
        (9, 1, 200, 2, 0, 0.0, 1),
        (1, 1, 300, 3, 0, 2.0, 0),        # self-transfer
        (2, 1, 400, 4, 0, 5.0, 3),
        (1, 7, 900, 9, 0, 1.0, 4),        # after account 1's cut
        (3, 8, 150, 1, 1, 0.5, 2),
    ]
    return pd.DataFrame(rows, columns=["src", "dst", "timestamp", "block_number", "tx_index", "value_eth", "method"])


def _accounts():
    return pd.DataFrame({"label": [1, 0], "split": ["train", "train"], "first": [100, 150], "cut": [500, 500]},
                        index=pd.Index([1, 3]))


def test_call_codes_map_known_methods_and_default_to_other():
    lookup = inp.call_codes(NAMES, other_code=len(NAMES))
    assert [inp.CALLS[k] for k in lookup] == ["PLAIN", "TOKEN", "APPROVE", "SWAP", "OTHER", "OTHER"]


def test_events_respect_the_cut_and_count_self_transfers_once():
    ev = inp.events_table(_tx(), _accounts(), inp.call_codes(NAMES, len(NAMES)))
    one = ev[ev["acct"] == 1]
    assert one["timestamp"].tolist() == [100, 200, 300, 400]          # 900 is after the cut
    assert one["direction_in"].tolist() == [0, 1, 0, 1]                # self-transfer kept once, as OUT
    assert np.isnan(one["gap"].iloc[0]) and one["gap"].iloc[1:].tolist() == [100, 100, 100]
    assert ev[ev["acct"] == 3]["timestamp"].tolist() == [150]


def test_last_events_keeps_the_most_recent_in_order():
    ev = pd.DataFrame({"acct": [1] * 40 + [2] * 3, "timestamp": list(range(40)) + [5, 6, 7]})
    w = inp.last_events(ev, n=30)
    assert w[w.acct == 1]["timestamp"].tolist() == list(range(10, 40))
    assert w[w.acct == 2]["timestamp"].tolist() == [5, 6, 7]


def test_amount_and_gap_bins():
    edges = [1.0, 2.0, 3.0, 4.0]
    assert inp.amount_bin([0.0, 0.5, 1.0, 2.5, 4.0, 9.0], edges).tolist() == [0, 1, 2, 3, 5, 5]
    assert inp.gap_bin([np.nan, 30, 60, 4000, 90000, 10 ** 7]).tolist() == [0, 1, 2, 3, 4, 5]


def test_numeric_and_token_views_encode_the_same_events():
    ev = inp.events_table(_tx(), _accounts(), inp.call_codes(NAMES, len(NAMES)))
    num = inp.numeric_events(ev)
    tok = inp.event_tokens(ev, [0.6, 1.5, 3.0, 10.0])
    names = inp.FEATURE_NAMES
    for row, text in zip(num, tok):
        words = text.split()
        assert len(words) == inp.TOKENS_PER_EVENT and words[0] == "[TXN]"
        assert (words[1] == "DIR_IN") == bool(row[names.index("direction_in")])
        assert (words[2] == "AMT_ZERO") == bool(row[names.index("zero_value")])
        call = inp.CALLS[int(np.argmax(row[3:3 + len(inp.CALLS)]))]
        assert words[3] == f"CALL_{call}"
        assert (words[6] == "GAP_FIRST") == bool(row[names.index("is_first")])
    assert set(" ".join(tok).split()) <= set(inp.VOCAB)


def test_sequences_pad_and_keep_order():
    ev = inp.events_table(_tx(), _accounts(), inp.call_codes(NAMES, len(NAMES)))
    seq, lengths, labels = inp.sequences(ev, [1, 3], [1, 0])
    assert lengths.tolist() == [4, 1] and labels.tolist() == [1.0, 0.0]
    assert seq.shape == (2, inp.MAX_EVENTS, len(inp.FEATURE_NAMES))
    assert not seq[1, 1:].any()                                     # padding stays zero
    log_value = inp.FEATURE_NAMES.index("log_value")
    assert seq[0, :4, log_value] == pytest.approx(np.log1p([1.0, 0.0, 2.0, 5.0]))


def test_sequences_refuse_an_account_without_events():
    ev = inp.events_table(_tx(), _accounts(), inp.call_codes(NAMES, len(NAMES)))
    with pytest.raises(ValueError):
        inp.sequences(ev[ev.acct == 1], [1, 3], [1, 0])


def test_token_frame_wraps_and_counts():
    ev = inp.events_table(_tx(), _accounts(), inp.call_codes(NAMES, len(NAMES)))
    frame = inp.token_frame(ev, [1, 3], [1, 0], [0.6, 1.5, 3.0, 10.0])
    assert frame["tokens"].str.startswith("[CLS] [TXN]").all() and frame["tokens"].str.endswith("[SEP]").all()
    assert frame["n_tokens"].tolist() == [2 + 4 * inp.TOKENS_PER_EVENT, 2 + 1 * inp.TOKENS_PER_EVENT]
    assert inp.MAX_LENGTH >= 2 + inp.MAX_EVENTS * inp.TOKENS_PER_EVENT


def test_counterparty_degree_is_zero_for_contract_creation():
    events = pd.DataFrame({"cp": [2, -1, 0]})
    deg = np.array([5, 1, 7])
    assert inp.counterparty_degree(events, deg).tolist() == [7, 0, 5]
