"""A tiny synthetic SAML-D file, run through the real raw.convert and inputs.build, for the tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.saml_d import inputs as inp
from src.saml_d import raw

N_ACCOUNTS = 120
LAUNDERERS = 12


def raw_frame(n_rows=4000, seed=0):
    """Rows in the CSV's format. Accounts 0..LAUNDERERS-1 launder part of what they send, all period long."""
    rng = np.random.default_rng(seed)
    secs = np.sort(rng.integers(0, 100 * 86400, n_rows))
    stamp = pd.Timestamp("2023-01-01") + pd.to_timedelta(secs, unit="s")
    src = rng.integers(0, N_ACCOUNTS, n_rows)
    dst = rng.integers(0, N_ACCOUNTS, n_rows)
    dst = np.where(dst == src, (dst + 1) % N_ACCOUNTS, dst)
    bad = (src < LAUNDERERS) & (rng.random(n_rows) < 0.4)
    typology = np.where(bad, np.where(src % 2 == 0, "Fan_Out", "Behavioural_Change_1"),
                        np.where(rng.random(n_rows) < 0.5, "Normal_Fan_Out", "Normal_Group"))
    abroad = rng.random(n_rows) < 0.1
    return pd.DataFrame({
        "Time": stamp.strftime("%H:%M:%S"), "Date": stamp.strftime("%Y-%m-%d"),
        "Sender_account": 10 ** 9 + 7 * src, "Receiver_account": 10 ** 9 + 7 * dst,
        "Amount": np.round(np.exp(rng.normal(7, 1, n_rows)) + 1000 * bad, 2),
        "Payment_currency": np.where(abroad, "Dirham", "UK pounds"),
        "Received_currency": np.where(abroad & (rng.random(n_rows) < 0.5), "Dirham", "UK pounds"),
        "Sender_bank_location": "UK", "Receiver_bank_location": np.where(abroad, "UAE", "UK"),
        "Payment_type": np.asarray(raw.PAYMENT_TYPES)[rng.integers(0, len(raw.PAYMENT_TYPES), n_rows)],
        "Is_laundering": bad.astype(int), "Laundering_type": typology})


def make_inputs(root, n_rows=4000, seed=0):
    """Write the CSV, convert it, build the study inputs. Returns (raw frame, data dir, inputs dir)."""
    frame = raw_frame(n_rows, seed)
    root.mkdir(parents=True, exist_ok=True)
    csv = root / "SAML-D.csv"
    frame.to_csv(csv, index=False)
    data = root / "processed"
    raw.convert(csv=csv, out=data)
    inp.build(data=data, out=data / "v1")
    return frame, data, data / "v1"
