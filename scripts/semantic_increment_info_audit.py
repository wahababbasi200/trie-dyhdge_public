"""
semantic_increment_info_audit.py
--------------------------------
Check I1 of docs/SEMANTIC_INCREMENT_ANALYSIS.md: is the semantic view's input a deterministic function of
the temporal view's input? If every token is a function of T's event vector, S cannot carry information T
lacks (data-processing inequality), and any S-over-T gain must come from learnability.

Each check groups events by their exact T vector (the float32 vector the BiLSTM reads, before scaling)
and counts vectors that map to more than one token; it also reports how many distinct T vectors each
token pattern merges (the information the tokens discard).

Commands:
    samld     real SAML-D windows, periods 1-4, built with src/saml_d/inputs.py's own functions
              (needs data/processed/saml_d/transactions.parquet from `python -m src.saml_d.raw convert`)
    b4e       src/eth_phish/inputs.py's numeric_events / event_tokens on 1,000,000 synthetic events
              (the B4E data is not on this machine; the functions are the registered ones)
    paysim    real PaySim (cache of scripts/semantic_increment_paysim.py build): per-event balance tokens
              against the 12-d vector, and SEG against what T's sequence implies when it holds the whole history
Outputs: results/analysis/semantic_increment_2026-11-21/info_audit_<dataset>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json  # noqa: E402

OUT = ROOT / "results" / "analysis" / "semantic_increment_2026-11-21"


def function_check(vectors, tokens):
    """vectors (n, d) float32, tokens (n,) str -> collisions and merge statistics."""
    v = np.ascontiguousarray(vectors, dtype=np.float32)
    keys = v.view(np.dtype((np.void, v.dtype.itemsize * v.shape[1]))).ravel()
    frame = pd.DataFrame({"v": pd.factorize(keys)[0], "t": pd.factorize(np.asarray(tokens))[0]})
    per_vector = frame.groupby("v")["t"].nunique()
    per_token = frame.groupby("t")["v"].nunique()
    return {"events": int(len(frame)), "distinct_T_vectors": int(len(per_vector)),
            "distinct_token_patterns": int(len(per_token)),
            "T_vectors_with_more_than_one_token": int((per_vector > 1).sum()),
            "events_in_colliding_vectors": int(frame["v"].isin(per_vector.index[per_vector > 1]).sum()),
            "median_T_vectors_per_token_pattern": float(per_token.median()),
            "max_T_vectors_per_token_pattern": int(per_token.max())}


def samld():
    from src.saml_d import inputs as si
    data = ROOT / "data" / "processed" / "saml_d"
    tx = pd.read_parquet(data / "transactions.parquet")
    tx["row"] = np.arange(len(tx), dtype=np.int64)
    _, period = si.period_bounds(tx["ts"].to_numpy())
    tx["period"] = period
    windows = {}
    for k in range(1, si.N_PERIODS):
        lo, hi = si.window_rows(period, k)
        w = tx.iloc[lo:hi]
        active, label, _, _ = si.period_samples(w, k)
        windows[k] = si.last_events(si.events_table(w, active, k))
        print(f"period {k}: {len(active):,} samples, {len(windows[k]):,} window events", flush=True)
    edges = si.fit_amount_edges(pd.concat([windows[k] for k in si.SAMPLE_PERIODS["train"]]))
    result = {"amount_edges": edges, "periods": {}}
    for k, win in windows.items():
        vec = si.numeric_events(win)
        tok = si.event_tokens(win, edges).str.replace(si.NOW_TOKEN + " ", "", regex=False).to_numpy()
        check = function_check(vec, tok)
        # PERIOD_NOW sits before the first event whose in_label_period flag is 1 (T's last column)
        now = win["now"].to_numpy() == 1
        first_now = now & (win.groupby("acct")["now"].cumsum().to_numpy() == 1)
        lead = si.event_tokens(win, edges).str.startswith(si.NOW_TOKEN).to_numpy()
        check["now_marker_matches_T_flag"] = bool((lead == first_now).all())
        check["split"] = si.SPLIT_OF_PERIOD[k]
        result["periods"][str(k)] = check
        print(k, check, flush=True)
    result["pass_I1"] = all(p["T_vectors_with_more_than_one_token"] == 0 and p["now_marker_matches_T_flag"]
                            for p in result["periods"].values())
    atomic_json(OUT / "info_audit_samld.json", result)
    print("I1 pass:", result["pass_I1"])


def b4e(n=1_000_000, seed=0):
    from src.eth_phish import inputs as ei
    rng = np.random.default_rng(seed)
    ts = rng.integers(1_500_000_000, 1_700_000_000, n)
    stamp = pd.to_datetime(ts, unit="s")
    value = np.where(rng.random(n) < 0.3, 0.0, np.exp(rng.normal(-1, 3, n)))
    gap = np.where(rng.random(n) < 0.1, np.nan, np.exp(rng.uniform(0, 16, n)).round())
    ev = pd.DataFrame({"direction_in": rng.integers(0, 2, n), "value_eth": value,
                       "call": rng.integers(0, len(ei.CALLS), n), "gap": gap,
                       "hour": stamp.hour.astype(np.int8), "weekday": stamp.weekday.astype(np.int8),
                       "minute_of_day": (stamp.hour * 60 + stamp.minute).astype(np.int16)})
    edges = [0.01, 0.1, 1.0, 10.0]
    check = function_check(ei.numeric_events(ev), ei.event_tokens(ev, edges).to_numpy())
    check["note"] = "synthetic events through the registered numeric_events and event_tokens; B4E data not on this machine"
    check["pass_I1"] = check["T_vectors_with_more_than_one_token"] == 0
    atomic_json(OUT / "info_audit_b4e.json", check)
    print(check)


def paysim():
    import scripts.semantic_increment_paysim as sp
    seg_cfg = json.loads(sp.SEG_CFG.read_text(encoding="utf-8"))
    result = {}
    for split in sp.SPLITS:
        seq = np.load(sp.CACHE / f"{split}_seq.npy", mmap_mode="r")
        meta = np.load(sp.CACHE / f"{split}_meta.npz")
        lengths, labels = meta["lengths"], meta["labels"]
        valid = np.arange(sp.MAX_EVENTS)[None, :] < lengths[:, None]
        ev = np.asarray(seq[valid])
        bal = np.char.add(np.asarray(sp.SEND_NAMES)[ev[:, 15:20].argmax(1)],
                          np.asarray(sp.DEST_NAMES)[ev[:, 20:24].argmax(1)])
        check = {"balance_tokens_vs_12d_vector": function_check(ev[:, :sp.BASE], bal)}
        # SEG from what T's sequence implies (count, volume, duration), for accounts T sees in full
        base = np.asarray(seq[:, :, :sp.BASE], dtype=np.float64)
        step = np.rint(base[:, :, 10] * 30) * 24 + np.rint(base[:, :, 9] * 24)
        last = step[np.arange(len(step)), lengths - 1]
        frame = pd.DataFrame({"txn_count": lengths, "active_duration": last - step[:, 0],
                              "total_volume": (np.expm1(base[:, :, 0]) * valid).sum(1)})
        implied = pd.Series(sp.assign_segments(frame, seg_cfg)).map({s: k for k, s in enumerate(sp.SEG_NAMES)}).to_numpy()
        token = np.asarray(seq[:, 0, 12:15]).argmax(1)
        full = lengths < sp.MAX_EVENTS            # the whole history is inside T's window
        check["segment"] = {
            "accounts": int(len(lengths)), "whole_history_in_T": int(full.sum()),
            "share_truncated": float(1 - full.mean()),
            "share_truncated_by_label": {str(y): float(1 - full[labels == y].mean()) for y in (0, 1)},
            "SEG_equals_T_implied_when_whole_history_in_T": float((implied[full] == token[full]).mean()),
            "SEG_equals_T_implied_when_truncated": float((implied[~full] == token[~full]).mean()) if (~full).any() else None}
        result[split] = check
        print(split, json.dumps(check, indent=1), flush=True)
    atomic_json(OUT / "info_audit_paysim.json", result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["samld", "b4e", "paysim"])
    {"samld": samld, "b4e": b4e, "paysim": paysim}[p.parse_args(argv).command]()


if __name__ == "__main__":
    main()
