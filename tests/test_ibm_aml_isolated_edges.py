"""Isolated-edge probe: pattern flags, causal as-of features, account aggregation and checks."""
import numpy as np
import pandas as pd
import pytest

from src.ibm_aml import isolated_edges as ie


def _tx():
    rows = [  # t, src, dst, amount, format, laundering
        (0, "001_A", "002_B", 100.0, "ACH", 0),
        (0, "001_A", "003_C", 50.0, "Cheque", 0),
        (5, "002_B", "001_A", 20.0, "Wire", 0),
        (10, "001_A", "002_B", 30.0, "ACH", 1),
        (12, "004_D", "003_C", 7.0, "Cash", 1),
    ]
    tx = pd.DataFrame(rows, columns=["t", "src", "dst", "amt_usd", "fmt", "is_laundering"])
    tx["ts"] = pd.Timestamp("2022-09-01") + pd.to_timedelta(tx["t"], unit="min")
    tx["amt_paid"] = tx["amt_recv"] = tx["amt_usd"]
    tx["curr_paid"] = tx["curr_recv"] = "US Dollar"
    tx["from_bank"] = tx["src"].str[:3]
    tx["to_bank"] = tx["dst"].str[:3]
    return tx


def test_attach_patterns_flags_one_to_one():
    tx = _tx()
    matched = tx.iloc[[3]][["t", "src", "dst", "amt_recv"]]
    out = ie.attach_patterns(tx, matched)
    assert out["is_pattern"].tolist() == [0, 0, 0, 1, 0]
    assert out["is_unpatterned"].tolist() == [0, 0, 0, 0, 1]


def test_attach_patterns_rejects_unmatched_and_unlabelled():
    tx = _tx()
    with pytest.raises(ValueError):
        ie.attach_patterns(tx, pd.DataFrame({"t": [99], "src": ["x"], "dst": ["y"], "amt_recv": [1.0]}))
    with pytest.raises(ValueError):   # a normal transaction cannot be a pattern transaction
        ie.attach_patterns(tx, tx.iloc[[0]][["t", "src", "dst", "amt_recv"]])


def test_history_uses_strictly_earlier_minutes_only():
    f = ie.build_features(_tx())
    late = f.iloc[3]                      # A -> B at minute 10
    assert late["s_n_out"] == 2 and late["s_n_in"] == 1
    assert late["s_ncp_out"] == 2 and late["s_ncp_in"] == 1
    assert late["s_age"] == 10 and late["s_since_prev"] == 5
    assert late["s_f0_out"] == pytest.approx(0.5)          # one of A's two earlier sends was ACH
    assert late["s_vol_out"] == pytest.approx(np.log1p(150.0))
    assert late["r_n_in"] == 1 and late["r_n_out"] == 1 and late["r_age"] == 10
    assert late["pair_prev"] == 1 and late["pair_first"] == 0
    first = f.iloc[0]                     # same minute as the other first send: nothing earlier
    assert first["s_n_out"] == 0 and first["s_age"] == -1 and first["s_since_prev"] == -1
    assert first["pair_prev"] == 0 and first["pair_first"] == 1
    # The laundering label never enters a feature.
    assert not any("laund" in c for c in f.columns)


def test_future_transactions_do_not_change_past_features():
    tx = _tx()
    full = ie.build_features(tx)
    cut = ie.build_features(tx[tx["t"] <= 5].reset_index(drop=True))
    pd.testing.assert_frame_equal(full.iloc[:3].reset_index(drop=True), cut, check_dtype=False)


def test_unknown_format_is_rejected():
    tx = _tx()
    tx.loc[0, "fmt"] = "Barter"
    with pytest.raises(ValueError):
        ie.build_features(tx)


def test_feature_sets_are_nested():
    sets = ie.feature_sets(list(ie.build_features(_tx()).columns))
    assert set(sets["F0"]) < set(sets["F1"]) < set(sets["F2"])
    assert not any(c.startswith(("s_", "r_", "pair")) for c in sets["F0"])
    assert all(c.startswith("s_") for c in set(sets["F1"]) - set(sets["F0"]))


def test_account_scores_take_the_max_and_need_every_instance():
    scores = np.array([0.1, 0.7, 0.3])
    dst = np.array(["B", "B", "C"])
    assert ie.account_scores(scores, dst, ["C", "B"]).tolist() == [0.3, 0.7]
    with pytest.raises(ValueError):
        ie.account_scores(scores, dst, ["B", "Z"])


def _frame(f2_ap, pna_ap, control_auc, f1_edge, f0_edge, alternate=False):
    rows = []
    for i, seed in enumerate(ie.SEEDS):
        jitter = 0.001 * (i - 2) * (-1) ** i if alternate else 0.001 * i   # alternate: mean ~0, CI spans 0
        rows += [
            {"seed": seed, "model": "F2", "level": "account", "ap": f2_ap + jitter},
            {"seed": seed, "model": "MultiPNA_recv", "level": "account", "ap": pna_ap},
            {"seed": seed, "model": "pattern_control_F2", "level": "edge", "auc": control_auc},
            {"seed": seed, "model": "F1", "level": "edge", "ap": f1_edge + jitter},
            {"seed": seed, "model": "F0", "level": "edge", "ap": f0_edge},
        ]
    return pd.DataFrame(rows)


def _contrasts(frame):
    from src.ibm_aml.multipna_view import paired

    def s(model, level):
        return frame[(frame.model == model) & (frame.level == level)].set_index("seed").loc[list(ie.SEEDS), "ap"].to_numpy()
    return {"account AP F2 - MultiPNA": paired(s("F2", "account") - s("MultiPNA_recv", "account")),
            "edge AP F1 - F0": paired(s("F1", "edge") - s("F0", "edge"))}


def test_checks_pass_when_signal_is_strong():
    frame = _frame(f2_ap=0.20, pna_ap=0.03, control_auc=0.97, f1_edge=0.05, f0_edge=0.01)
    checks = ie.evaluate_checks(frame, _contrasts(frame))
    assert checks["I0"]["passed"] and checks["I1"]["passed"] and checks["I2"]["passed"]


def test_checks_fail_when_signal_is_weak():
    frame = _frame(f2_ap=0.04, pna_ap=0.03, control_auc=0.80, f1_edge=0.01, f0_edge=0.01, alternate=True)
    checks = ie.evaluate_checks(frame, _contrasts(frame))
    assert not checks["I0"]["passed"] and not checks["I1"]["passed"] and not checks["I2"]["passed"]
