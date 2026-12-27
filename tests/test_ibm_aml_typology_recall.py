"""Typology recall: pattern parsing and matching, group masks, metrics and checks."""
import numpy as np
import pandas as pd
import pytest

from src.ibm_aml import typology_recall as tr

PATTERNS = """BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out
2022/09/01 00:10,001,A1,002,B1,10.00,US Dollar,10.00,US Dollar,ACH,1
2022/09/01 00:20,001,A1,003,C1,20.50,US Dollar,20.50,US Dollar,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops
2022/09/01 00:30,002,B1,001,A1,5.00,Euro,5.00,Euro,Wire,1
END LAUNDERING ATTEMPT - CYCLE
"""


def _tx():
    rows = [  # ts, src, dst, amount, laundering
        ("2022-09-01 00:10", "001_A1", "002_B1", 10.00, 1),
        ("2022-09-01 00:20", "001_A1", "003_C1", 20.50, 1),
        ("2022-09-01 00:30", "002_B1", "001_A1", 5.00, 1),
        ("2022-09-01 00:40", "004_D1", "005_E1", 7.00, 1),    # laundering outside every pattern
        ("2022-09-01 00:50", "006_F1", "002_B1", 3.00, 0),
        ("2022-09-01 00:55", "007_G1", "006_F1", 3.00, 0),
    ]
    tx = pd.DataFrame(rows, columns=["ts", "src", "dst", "amt_recv", "is_laundering"])
    tx["ts"] = pd.to_datetime(tx["ts"])
    tx["t"] = ((tx["ts"] - tx["ts"].min()).dt.total_seconds() // 60).astype(np.int64)
    return tx


@pytest.fixture
def patterns(tmp_path):
    path = tmp_path / "patterns.txt"
    path.write_text(PATTERNS, encoding="utf-8")
    return tr.parse_patterns(path)


def test_parse_patterns(patterns):
    assert list(patterns["typology"]) == ["FAN-OUT", "FAN-OUT", "CYCLE"]
    assert list(patterns["attempt"]) == [0, 0, 1]
    assert patterns.loc[1, "dst"] == "003_C1" and patterns.loc[1, "amt_recv"] == 20.5


def test_unknown_typology_is_refused(tmp_path):
    path = tmp_path / "p.txt"
    path.write_text(PATTERNS.replace("CYCLE:", "SMURF:"), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown typologies"):
        tr.parse_patterns(path)


def test_match_patterns_one_to_one(patterns):
    matched = tr.match_patterns(_tx(), patterns)
    assert list(matched["t"]) == [0, 10, 20]


def test_match_refuses_missing_or_unlabelled(patterns):
    tx = _tx()
    tx.loc[0, "is_laundering"] = 0
    with pytest.raises(ValueError, match="not labelled laundering"):
        tr.match_patterns(tx, patterns)
    with pytest.raises(ValueError, match="more than one"):
        tr.match_patterns(pd.concat([_tx(), _tx().iloc[[0]]], ignore_index=True), patterns)


def test_window_groups(patterns):
    tx = _tx()
    matched = tr.match_patterns(tx, patterns)
    # every account that received something is an instance
    accounts = pd.Index(sorted(set(tx["dst"])))           # 001_A1 002_B1 003_C1 005_E1 006_F1
    g = tr.window_groups(tx, matched, -1, 60, accounts)
    pick = lambda name: set(accounts[g[name]])            # noqa: E731
    assert pick("R:FAN-OUT") == {"002_B1", "003_C1"}
    assert pick("R:CYCLE") == {"001_A1"}
    assert pick("R:none") == {"005_E1"}
    assert pick("R:pattern") == {"001_A1", "002_B1", "003_C1"}
    assert pick("S") == set()                              # 004_D1 sent laundering but is no instance
    assert pick("_clean_negative") == {"006_F1"}
    # a window that ends before the cycle: A1 no longer a receiver, so it is sender-only
    g = tr.window_groups(tx, matched, -1, 15, accounts)
    assert set(accounts[g["S"]]) == {"001_A1"} and set(accounts[g["S:FAN-OUT"]]) == {"001_A1"}
    assert not g["R:CYCLE"].any()


def test_recall_at_k_and_ties():
    scores = np.array([0.9, 0.1, 0.9, 0.5])
    member = np.array([False, True, True, False])
    assert tr.recall_at_k(scores, member, k=1) == 0.0      # tie: table order keeps index 0 first
    assert tr.recall_at_k(scores, member, k=2) == 0.5
    assert tr.recall_at_k(scores, member, k=4) == 1.0
    assert np.isnan(tr.recall_at_k(scores, np.zeros(4, bool), k=2))


def test_group_auc_counts_ties_half():
    scores = np.array([0.8, 0.5, 0.5, 0.2])
    member = np.array([True, True, False, False])
    negative = ~member
    # pairs: (0.8 vs 0.5) 1, (0.8 vs 0.2) 1, (0.5 vs 0.5) 0.5, (0.5 vs 0.2) 1 -> 3.5 / 4
    assert tr.group_auc(scores, member, negative) == pytest.approx(0.875)


def test_checks_follow_the_registration():
    rows, contrasts = [], []
    for group in tr.RECEIVER_GROUPS + ("R:pattern", "S"):
        for model, value in (("MultiPNA_recv", 0.6), ("STG", 0.3)):
            rows.append({"window": "test_corrected", "group": group, "model": model, "recall_mean": value})
    rows.append({"window": "test_corrected", "group": "R:none", "model": "MultiPNA_recv", "recall_mean": 0.4})
    summary = pd.DataFrame(rows).drop_duplicates(["group", "model"], keep="last")
    for window in tr.WINDOWS:
        for group in tr.RECEIVER_GROUPS:
            for contrast in ("TP - P", "STP - TP"):
                adds = window == "test_corrected" and group in ("R:CYCLE", "R:STACK") and contrast == "TP - P"
                contrasts.append({"window": window, "group": group, "contrast": contrast,
                                  "verdict": "adds" if adds else "not detected", "mean_delta": 0.01})
    contrasts.append({"window": "test_corrected", "group": "S", "contrast": "MultiPNA_inv - TP",
                      "verdict": "adds", "mean_delta": 0.2, "ci95_low": 0.1, "ci95_high": 0.3})
    checks = tr.evaluate_checks(summary, contrasts)
    assert checks["T1"]["passed"]                          # 0.4 on R:none < 0.6 on R:pattern
    assert checks["T2"]["count"] == 9 and checks["T2"]["passed"]
    assert checks["T3"]["passed"]
    assert checks["T4"]["temporal_candidates"] == ["R:CYCLE", "R:STACK"] and not checks["T4"]["passed"]


def test_inputs_cover_every_registered_score():
    files = tr.input_files()
    assert len(files) == len(tr.SEEDS) * (len(tr.WINDOWS) * (2 + len(tr.HEADS)) + len(tr.CONTEXT))
    assert files[("MultiPNA_inv", 42, "val")] == (f"{tr.BENCHMARK}/seed_42/predictions_val.npz", "involved_scores")
