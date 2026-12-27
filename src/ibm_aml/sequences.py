"""
sequences.py
------------
Temporal-encoder input for IBM-AML: per-account ordered numeric sequences,
written in the same cache layout the PaySim BiLSTM and every tabular baseline
already read (`{split}_sequences.npz` + `{split}_account_ids.json` +
`scaler.npz`), so those pipelines need a cache path rather than new code.

Feature vector (31-d: 9 scalars + 7 payment formats + 15 currencies)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
PaySim's 12-d vector spent five dimensions on balances, which IBM-AML does not
have. The replacement uses what this dataset does carry:

    log_amount_usd          amount in the reference currency (see fx.py)
    currency_mismatch       paid and received currencies differ
    cross_bank, self_loop
    direction_is_receive    the account received (1) or sent (0) this one
    time_of_day, day_of_week, time_in_window, log_time_since_prev
    fmt_*                   7-way payment format one-hot
    cur_*                   15-way payment currency one-hot

Two corrections from the first version, both measured:

  * amounts are converted to a reference currency instead of pooled raw. Raw
    pooling made magnitude a proxy for currency (Bitcoin's median amount is 0,
    Yen's is six orders larger), so `log_amount` mostly encoded which currency
    a row used.
  * `log_conversion_gap` (paid minus received) is **gone**. It is identically
    zero for 100.0000% of same-currency rows and is pure FX arithmetic
    otherwise, so it carried no monetary information — subtracting yen from
    dollars is not a quantity. Currency identity now appears explicitly
    instead, which does carry signal: train-window laundering rates vary 3.7x
    across currencies.

Both directions are included and flagged by `direction_is_receive`, matching
the token sequences — see `tokenizer.py` for why.

Leakage rules (binding)
~~~~~~~~~~~~~~~~~~~~~~~
An instance's history is every transaction at or before **its own window end**,
truncated to the most recent `max_transactions`. Standardisation statistics are
fitted on the **train split's sequences only** and applied unchanged to
val/test, matching `ViewScaler` in the fusion code.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CURRENCIES = [
    "Australian Dollar", "Bitcoin", "Brazil Real", "Canadian Dollar", "Euro",
    "Mexican Peso", "Ruble", "Rupee", "Saudi Riyal", "Shekel", "Swiss Franc",
    "UK Pound", "US Dollar", "Yen", "Yuan",
]
CURRENCY_FEATURES = [f"cur_{c.lower().replace(' ', '_')}" for c in CURRENCIES]

FEATURE_NAMES = [
    "log_amount_usd",
    "currency_mismatch",
    "cross_bank",
    "self_loop",
    "direction_is_receive",
    "time_of_day",
    "day_of_week",
    "time_in_window",
    "log_time_since_prev",
    "fmt_ach",
    "fmt_bitcoin",
    "fmt_cash",
    "fmt_cheque",
    "fmt_credit_card",
    "fmt_reinvestment",
    "fmt_wire",
] + CURRENCY_FEATURES
FEATURE_DIM = len(FEATURE_NAMES)
MAX_TRANSACTIONS = 30

FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
# Binary columns must not be standardised — centring a 1.4%-rare flag turns it
# into a large negative constant and destroys its meaning.
BINARY_FEATURES = (["currency_mismatch", "cross_bank", "self_loop",
                    "direction_is_receive"]
                   + [f"fmt_{f.lower().replace(' ', '_')}" for f in FORMATS]
                   + CURRENCY_FEATURES)
SPLITS = ("train", "val", "test")


@dataclass
class SequenceData:
    """Padded sequences for one split. Mirrors the temporal encoder's container."""
    sequences: np.ndarray       # (n, max_len, FEATURE_DIM) float32
    lengths: np.ndarray         # (n,) int64
    labels: np.ndarray          # (n,) float32
    account_ids: List[str]


class PerFeatureScaler:
    """Standardise continuous features only, on train statistics only."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, mask: np.ndarray):
        self.mean, self.std, self.mask = mean, std, mask

    @classmethod
    def fit(cls, sequences: np.ndarray, lengths: np.ndarray) -> "PerFeatureScaler":
        valid = _valid_mask(sequences.shape[:2], lengths)
        flat = sequences[valid]
        mask = np.array([name not in BINARY_FEATURES for name in FEATURE_NAMES])
        # float64 accumulator: over ~5M float32 rows a float32 sum drifts enough
        # to leave a scaled feature visibly off-centre (day_of_week was 0.018).
        mean = np.where(mask, flat.mean(axis=0, dtype=np.float64), 0.0).astype(np.float32)
        std = np.where(mask, flat.std(axis=0, dtype=np.float64) + 1e-8, 1.0).astype(np.float32)
        return cls(mean, std, mask)

    def transform(self, sequences: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        out = (sequences - self.mean) / self.std
        # Padding must stay exactly zero or the LSTM's packed sequences and the
        # baselines' length-aware aggregates both see phantom values.
        out[~_valid_mask(sequences.shape[:2], lengths)] = 0.0
        return out.astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, std=self.std, mask=self.mask)

    @classmethod
    def load(cls, path: Path) -> "PerFeatureScaler":
        data = np.load(path)
        return cls(data["mean"], data["std"], data["mask"])


def _valid_mask(shape: Tuple[int, int], lengths: np.ndarray) -> np.ndarray:
    n, max_len = shape
    return np.arange(max_len)[None, :] < np.asarray(lengths)[:, None]


def transaction_features(df: pd.DataFrame, window_end: int) -> pd.DataFrame:
    """Per-transaction raw features, before per-account assembly.

    Produced once for the whole frame and reused for every split, so the cost
    is paid a single time over 5.08M rows.
    """
    if "amt_usd" not in df.columns:
        raise ValueError(
            "Expected an 'amt_usd' column — convert amounts with src/ibm_aml/fx.py "
            "before building features.")
    # float32 throughout: these are cast to float32 for the cache anyway, and a
    # float64 frame over 5M transactions is a 1.1 GiB pandas block that ran the
    # rebuild out of memory.
    out = pd.DataFrame(index=df.index)
    out["log_amount_usd"] = np.log1p(df["amt_usd"].to_numpy(np.float64)).astype(np.float32)
    out["currency_mismatch"] = (df["curr_recv"].astype(str).to_numpy()
                                != df["curr_paid"].astype(str).to_numpy()).astype(np.float32)
    out["cross_bank"] = (df["from_bank"].astype(str).to_numpy()
                         != df["to_bank"].astype(str).to_numpy()).astype(np.float32)
    out["self_loop"] = (df["src"].to_numpy() == df["dst"].to_numpy()).astype(np.float32)
    out["time_of_day"] = (df["ts"].dt.hour.to_numpy() / 24.0).astype(np.float32)
    out["day_of_week"] = (df["ts"].dt.dayofweek.to_numpy() / 7.0).astype(np.float32)
    out["time_in_window"] = (df["t"].to_numpy() / max(window_end, 1)).astype(np.float32)
    fmt = df["fmt"].astype(str).to_numpy()
    for name in FORMATS:
        out[f"fmt_{name.lower().replace(' ', '_')}"] = (fmt == name).astype(np.float32)
    # Currency identity is kept as its own signal rather than smuggled into the
    # amount: train-window laundering rates vary 3.7x across currencies
    # (Saudi Riyal 0.297% against a 0.08% baseline).
    currency = df["curr_paid"].astype(str).to_numpy()
    for name, column in zip(CURRENCIES, CURRENCY_FEATURES):
        out[column] = (currency == name).astype(np.float32)
    return out


def build_split_sequences(
    df: pd.DataFrame,
    features: pd.DataFrame,
    account_ids: Sequence[str],
    labels: Dict[str, int],
    window_end: int,
    max_transactions: int = MAX_TRANSACTIONS,
) -> SequenceData:
    """Assemble padded sequences for one split's account instances."""
    history_mask = (df["t"] <= window_end).to_numpy()
    wanted = pd.Index(pd.unique(np.asarray(account_ids, dtype=object)))

    # A self-transaction is ONE event for the account even though it appears on
    # both sides. Emitting it twice would consume two of the 30 history slots,
    # double-count it in every aggregate, and disagree with the graph, which
    # holds it as a single edge. It affects 87.5% of train instances here, so
    # this is not an edge case. The `self_loop` feature marks it; the row is
    # kept on the received side, matching the receiver-side label frame.
    self_loop = (df["src"] == df["dst"]).to_numpy()
    frames = []
    for direction, column in (("recv", "dst"), ("sent", "src")):
        keep = history_mask if direction == "recv" else (history_mask & ~self_loop)
        side = df.loc[keep, [column, "t"]].rename(columns={column: "account"})
        block = side[side["account"].isin(wanted)]
        joined = block.join(features.loc[block.index])
        joined["direction_is_receive"] = 1.0 if direction == "recv" else 0.0
        frames.append(joined)
    both = pd.concat(frames, ignore_index=True)
    both = both.sort_values(["account", "t"], kind="stable")

    position_from_end = both.groupby("account", observed=True).cumcount(ascending=False)
    both = both[position_from_end < max_transactions].reset_index(drop=True)

    # time since the previous transaction *in the account's own history*
    delta = both.groupby("account", observed=True)["t"].diff().fillna(0.0).to_numpy()
    both["log_time_since_prev"] = np.log1p(np.clip(delta, 0, None)).astype(np.float32)

    matrix = both[FEATURE_NAMES].to_numpy(dtype=np.float32)
    accounts = both["account"].to_numpy()
    if len(accounts):
        starts = np.flatnonzero(np.r_[True, accounts[1:] != accounts[:-1]])
        ends = np.r_[starts[1:], len(accounts)]
    else:
        starts = ends = np.empty(0, dtype=np.int64)

    ordered_ids = [str(a) for a in accounts[starts]]
    n = len(ordered_ids)
    sequences = np.zeros((n, max_transactions, FEATURE_DIM), dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int64)
    for row, (start, end) in enumerate(zip(starts, ends)):
        span = end - start
        sequences[row, :span] = matrix[start:end]
        lengths[row] = span

    missing = set(map(str, wanted)) - set(ordered_ids)
    if missing:
        raise ValueError(
            f"{len(missing)} split accounts have no history at or before "
            f"window_end={window_end} (e.g. {sorted(missing)[:3]}).")

    label_array = np.array([labels[a] for a in ordered_ids], dtype=np.float32)
    logger.info("  %d accounts, mean length %.1f, %d positive",
                n, lengths.mean(), int(label_array.sum()))
    return SequenceData(sequences, lengths, label_array, ordered_ids)


def build_all(
    df: pd.DataFrame,
    split_tables: Dict[str, pd.DataFrame],
    max_transactions: int = MAX_TRANSACTIONS,
) -> Tuple[Dict[str, SequenceData], PerFeatureScaler]:
    """Build every split, fit the scaler on train, apply it everywhere."""
    window_ends = {s: int(t["window_end"].iloc[0]) for s, t in split_tables.items()}
    # time_in_window is normalised by the widest boundary so the feature is
    # comparable across splits rather than re-scaled per window.
    features = transaction_features(df, window_ends["test"])

    raw: Dict[str, SequenceData] = {}
    for split in SPLITS:
        table = split_tables[split]
        logger.info("Building %s sequences (window_end=%d)...", split, window_ends[split])
        raw[split] = build_split_sequences(
            df, features, table.index.to_numpy().astype(str),
            table["is_fraud_receiver"].to_dict(), window_ends[split], max_transactions)

    scaler = PerFeatureScaler.fit(raw["train"].sequences, raw["train"].lengths)
    for split in SPLITS:
        raw[split].sequences = scaler.transform(raw[split].sequences, raw[split].lengths)
    return raw, scaler


def save_cache(data: Dict[str, SequenceData], scaler: PerFeatureScaler,
               cache_dir: Path) -> None:
    """Write the layout the temporal encoder and baselines already read."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for split, sd in data.items():
        np.savez_compressed(cache_dir / f"{split}_sequences.npz",
                            sequences=sd.sequences, lengths=sd.lengths,
                            labels=sd.labels)
        (cache_dir / f"{split}_account_ids.json").write_text(json.dumps(sd.account_ids))
    scaler.save(cache_dir / "scaler.npz")
    # Feature names travel with the cache: the PaySim baselines hardcode a 12-d
    # name list, and anything reading this cache must use these instead.
    (cache_dir / "feature_names.json").write_text(json.dumps({
        "dataset": "ibm_aml_hi_small",
        "feature_names": FEATURE_NAMES,
        "feature_dim": FEATURE_DIM,
        "binary_features": BINARY_FEATURES,
        "max_transactions": MAX_TRANSACTIONS,
        "split_source": "data/processed/ibm_aml/{train,val,test}_accounts.parquet",
        "design": "window_instance",
    }, indent=2))
    logger.info("Sequence cache -> %s", cache_dir)


def load_cache(cache_dir: Path) -> Tuple[Dict[str, SequenceData], PerFeatureScaler]:
    cache_dir = Path(cache_dir)
    data = {}
    for split in SPLITS:
        npz = np.load(cache_dir / f"{split}_sequences.npz")
        ids = json.loads((cache_dir / f"{split}_account_ids.json").read_text())
        data[split] = SequenceData(npz["sequences"], npz["lengths"],
                                   npz["labels"], ids)
    return data, PerFeatureScaler.load(cache_dir / "scaler.npz")
