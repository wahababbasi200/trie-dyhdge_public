"""
sequence_builder.py
-------------------
Build ordered raw numeric feature sequences per receiver account for the
BiLSTM temporal encoder.

Key design decisions:
- Receiver-side labeling (same as semantic encoder): nameDest accounts are
  labeled fraudulent if ANY incoming transaction had isFraud=1.
- Temporal split by last_step (same boundaries as semantic encoder).
- Raw numeric features (NOT tokenized) — this is the key distinction from
  the semantic encoder and the basis of the parallel dual-input novelty.
- Recency truncation to max_transactions most recent transactions per account.
- Feature normalization fitted on training set only (anti-leakage).

Features per transaction (12-d):
  0. amount (log1p-scaled, then standardized)
  1. oldbalanceOrg (log1p-scaled, then standardized)
  2. newbalanceOrig (log1p-scaled, then standardized)
  3. oldbalanceDest (log1p-scaled, then standardized)
  4. newbalanceDest (log1p-scaled, then standardized)
  5. balance_delta_org = newbalanceOrig - oldbalanceOrg (standardized)
  6. balance_delta_dest = newbalanceDest - oldbalanceDest (standardized)
  7. drain_ratio = amount / (oldbalanceOrg + 1)  (clipped, standardized)
  8. type_is_transfer (binary: 1 if TRANSFER, 0 if CASH_OUT)
  9. time_of_day = step % 24 / 24  (cyclical, already [0,1])
 10. day_in_sim = step // 24 / 30  (normalized by total sim days)
 11. time_since_prev (hours since previous txn to this account, standardized)
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FRAUD_TYPES = {"TRANSFER", "CASH_OUT"}
FEATURE_DIM = 12
MAX_TRANSACTIONS = 30


@dataclass
class SequenceData:
    """Container for one split's sequence data."""
    sequences: np.ndarray    # (n_accounts, max_txns, feature_dim), padded
    lengths: np.ndarray      # (n_accounts,), actual sequence lengths
    labels: np.ndarray       # (n_accounts,), binary fraud labels
    account_ids: List[str]   # account identifiers


def load_and_filter_paysim(csv_path: str) -> pd.DataFrame:
    """Load PaySim CSV and filter to TRANSFER + CASH_OUT only."""
    logger.info("Loading PaySim from %s", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    logger.info("Loaded %d rows", len(df))

    df = df[df["type"].isin(FRAUD_TYPES)].copy()
    df = df.sort_values(["nameDest", "step"]).reset_index(drop=True)
    logger.info("Filtered to TRANSFER+CASH_OUT: %d rows, %d fraud",
                len(df), df["isFraud"].sum())
    return df


def build_receiver_accounts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate to receiver account level with temporal split metadata.
    Mirrors semantic_encoder/data/preprocess.py:build_receiver_dataset().
    """
    agg = df.groupby("nameDest").agg(
        txn_count=("amount", "count"),
        last_step=("step", "max"),
        is_fraud_receiver=("isFraud", "max"),
    )
    agg.index.name = "account_id"
    logger.info("Receiver accounts: %d total, %d fraud (%.4f%%)",
                len(agg), agg["is_fraud_receiver"].sum(),
                100 * agg["is_fraud_receiver"].mean())
    return agg


def load_canonical_split(
    preprocessing_dir: "str | Path",
) -> Tuple[set, set, set]:
    """
    Load the canonical account split from the semantic pipeline's
    {train,val,test}_accounts.parquet files.

    Both pipelines used to recompute the split independently with
    ``sort_values("last_step")`` and a fixed index cut. Thousands of accounts
    share the boundary last_step values, and the tie permutation of the
    unstable sort differed between environments — so the two pipelines
    disagreed on ~5,700 boundary accounts. The parquets written by the
    semantic pipeline (which the published bert_scratch results used) are
    therefore the single source of truth for split membership.
    """
    pdir = Path(preprocessing_dir)
    splits = []
    for name in ("train", "val", "test"):
        path = pdir / f"{name}_accounts.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Canonical split file missing: {path} — cannot build temporal "
                "sequences without the semantic pipeline's split parquets."
            )
        splits.append(set(pd.read_parquet(path, columns=[]).index))

    train_ids, val_ids, test_ids = splits
    assert not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids), \
        "Canonical split parquets overlap — corrupted split files."
    logger.info("Canonical split loaded — train: %d, val: %d, test: %d",
                len(train_ids), len(val_ids), len(test_ids))
    return train_ids, val_ids, test_ids


def _extract_raw_features(group: pd.DataFrame) -> np.ndarray:
    """
    Extract raw numeric features from a group of transactions for one account.

    Parameters
    ----------
    group : pd.DataFrame
        Transactions for one nameDest, sorted by step ascending.

    Returns
    -------
    np.ndarray of shape (n_txns, FEATURE_DIM)
    """
    n = len(group)
    features = np.zeros((n, FEATURE_DIM), dtype=np.float32)

    amount = group["amount"].values
    old_bal_org = group["oldbalanceOrg"].values
    new_bal_org = group["newbalanceOrig"].values
    old_bal_dest = group["oldbalanceDest"].values
    new_bal_dest = group["newbalanceDest"].values
    steps = group["step"].values
    txn_type = group["type"].values

    features[:, 0] = np.log1p(amount)
    features[:, 1] = np.log1p(old_bal_org)
    features[:, 2] = np.log1p(new_bal_org)
    features[:, 3] = np.log1p(old_bal_dest)
    features[:, 4] = np.log1p(new_bal_dest)
    features[:, 5] = new_bal_org - old_bal_org
    features[:, 6] = new_bal_dest - old_bal_dest
    features[:, 7] = np.clip(amount / (old_bal_org + 1.0), 0, 100)
    features[:, 8] = (txn_type == "TRANSFER").astype(np.float32)
    features[:, 9] = (steps % 24) / 24.0
    features[:, 10] = (steps // 24) / 30.0

    # Time since previous transaction (in hours/steps)
    time_deltas = np.zeros(n, dtype=np.float32)
    if n > 1:
        time_deltas[1:] = np.diff(steps).astype(np.float32)
    features[:, 11] = time_deltas

    return features


def build_sequences(
    df: pd.DataFrame,
    account_ids: set,
    accounts_meta: pd.DataFrame,
    max_transactions: int = MAX_TRANSACTIONS,
) -> Tuple[Dict[str, np.ndarray], List[str], np.ndarray, np.ndarray]:
    """
    Build padded numeric sequences for a set of accounts.

    Parameters
    ----------
    df : pd.DataFrame
        Full filtered transaction dataframe, sorted by (nameDest, step).
    account_ids : set
        Account IDs belonging to this split.
    accounts_meta : pd.DataFrame
        Account-level metadata with is_fraud_receiver column.
    max_transactions : int
        Recency truncation: keep only the last max_transactions per account.

    Returns
    -------
    raw_features : dict mapping account_id -> np.ndarray (n_txns, FEATURE_DIM)
    ordered_ids : list of account IDs in order
    labels : np.ndarray of shape (n_accounts,)
    lengths : np.ndarray of shape (n_accounts,)
    """
    # Filter transactions to accounts in this split
    mask = df["nameDest"].isin(account_ids)
    split_df = df[mask]
    grouped = split_df.groupby("nameDest")

    raw_features = {}
    ordered_ids = []
    labels = []
    lengths = []

    for acct_id, group in grouped:
        group_sorted = group.sort_values("step")
        # Recency truncation
        if len(group_sorted) > max_transactions:
            group_sorted = group_sorted.tail(max_transactions)

        feats = _extract_raw_features(group_sorted)
        raw_features[acct_id] = feats
        ordered_ids.append(acct_id)
        labels.append(int(accounts_meta.loc[acct_id, "is_fraud_receiver"]))
        lengths.append(len(feats))

    # Some accounts in the split might have 0 transactions in df
    # (shouldn't happen after filtering, but be safe)
    missing = account_ids - set(ordered_ids)
    if missing:
        logger.warning("%d accounts in split have no transactions — skipping", len(missing))

    return raw_features, ordered_ids, np.array(labels, dtype=np.int32), np.array(lengths, dtype=np.int32)


def pad_sequences(
    raw_features: Dict[str, np.ndarray],
    ordered_ids: List[str],
    max_len: int = MAX_TRANSACTIONS,
) -> np.ndarray:
    """
    Right-pad sequences to uniform length. Data occupies positions 0..L-1,
    padding fills L..max_len-1. This is required for pack_padded_sequence,
    which reads the first ``lengths[i]`` positions per sample.

    Transactions are already sorted ascending by step, so the most recent
    transaction is at position L-1 — the BiLSTM's final hidden state
    naturally captures it.

    Returns
    -------
    np.ndarray of shape (n_accounts, max_len, FEATURE_DIM), zero-padded.
    """
    n = len(ordered_ids)
    padded = np.zeros((n, max_len, FEATURE_DIM), dtype=np.float32)

    for i, acct_id in enumerate(ordered_ids):
        seq = raw_features[acct_id]
        seq_len = min(len(seq), max_len)
        # Right-pad: place sequence at the start
        padded[i, :seq_len, :] = seq[-seq_len:]

    return padded


class StandardScalerPerFeature:
    """
    Per-feature StandardScaler that handles 3D sequence data.
    Fits on (n_samples, seq_len, n_features) by flattening the first two dims.
    Skips binary features (columns where all values are 0 or 1).
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None
        self.binary_mask_ = None

    def fit(self, X: np.ndarray, lengths: np.ndarray) -> "StandardScalerPerFeature":
        """Fit on non-padded values only (right-padded: data at 0..L-1)."""
        n, max_len, d = X.shape
        # Collect all non-padded feature vectors
        all_feats = []
        for i in range(n):
            all_feats.append(X[i, :lengths[i], :])
        all_feats = np.concatenate(all_feats, axis=0)  # (total_txns, d)

        self.mean_ = all_feats.mean(axis=0)
        self.std_ = all_feats.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0  # avoid division by zero

        # Detect binary features: only 0s and 1s
        unique_vals = [set(np.unique(all_feats[:, j])) for j in range(d)]
        self.binary_mask_ = np.array([
            uv.issubset({0.0, 1.0}) for uv in unique_vals
        ])
        logger.info("Scaler fitted on %d vectors. Binary features: %s",
                     len(all_feats), np.where(self.binary_mask_)[0].tolist())
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize non-binary features; leave binary features untouched."""
        out = X.copy()
        for j in range(X.shape[2]):
            if not self.binary_mask_[j]:
                out[:, :, j] = (X[:, :, j] - self.mean_[j]) / self.std_[j]
        return out

    def save(self, path: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean_, std=self.std_,
                 binary_mask=self.binary_mask_)
        logger.info("Scaler saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "StandardScalerPerFeature":
        data = np.load(path)
        scaler = cls()
        scaler.mean_ = data["mean"]
        scaler.std_ = data["std"]
        scaler.binary_mask_ = data["binary_mask"]
        return scaler


def prepare_temporal_data(
    csv_path: str,
    max_transactions: int = MAX_TRANSACTIONS,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    cache_dir: Optional[str] = None,
) -> Tuple[SequenceData, SequenceData, SequenceData, StandardScalerPerFeature]:
    """
    End-to-end data preparation pipeline for the temporal encoder.

    1. Load and filter PaySim
    2. Build receiver accounts
    3. Temporal split (same as semantic encoder)
    4. Extract raw numeric sequences per account
    5. Pad sequences
    6. Fit scaler on training data, transform all splits

    Parameters
    ----------
    csv_path : str
        Path to PaySim CSV.
    max_transactions : int
        Recency truncation length.
    train_ratio, val_ratio : float
        Split ratios (test = 1 - train - val).
    cache_dir : str, optional
        If provided, save/load preprocessed arrays from this directory.

    Returns
    -------
    train_data, val_data, test_data : SequenceData
    scaler : StandardScalerPerFeature (fitted on training only)
    """
    # Check cache
    if cache_dir:
        cache_path = Path(cache_dir)
        if (cache_path / "train_sequences.npz").exists():
            logger.info("Loading cached temporal data from %s", cache_path)
            return _load_cache(cache_path)

    # Step 1-2: Load and aggregate
    df = load_and_filter_paysim(csv_path)
    accounts = build_receiver_accounts(df)

    # Step 3: Canonical split from the semantic pipeline's parquets
    preprocessing_dir = (
        Path(__file__).resolve().parents[3] / "data" / "processed" / "preprocessing"
    )
    train_ids, val_ids, test_ids = load_canonical_split(preprocessing_dir)
    missing = (train_ids | val_ids | test_ids) - set(accounts.index)
    assert not missing, (
        f"{len(missing)} canonical-split accounts absent from filtered PaySim "
        f"— filtering rules diverged (e.g. {sorted(missing)[:3]})"
    )

    # Log fraud counts per split
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        split_accts = accounts.loc[accounts.index.isin(ids)]
        n_fraud = int(split_accts["is_fraud_receiver"].sum())
        logger.info("Split '%s': %d accounts, %d fraud (%.4f%%)",
                    name, len(ids), n_fraud, 100 * n_fraud / len(ids))

    # Step 4-5: Build and pad sequences
    splits = {}
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        raw, ordered, labels, lengths = build_sequences(
            df, ids, accounts, max_transactions
        )
        padded = pad_sequences(raw, ordered, max_transactions)
        splits[name] = (padded, lengths, labels, ordered)
        logger.info("Split '%s': %d sequences, max_len=%d",
                    name, len(ordered), max_transactions)

    # Step 6: Fit scaler on train, transform all
    scaler = StandardScalerPerFeature()
    scaler.fit(splits["train"][0], splits["train"][1])

    results = {}
    for name in ("train", "val", "test"):
        padded, lengths, labels, ordered = splits[name]
        scaled = scaler.transform(padded)
        # Zero out padding positions after scaling (right-padded: pad at end)
        for i in range(len(lengths)):
            if lengths[i] < max_transactions:
                scaled[i, lengths[i]:, :] = 0.0
        results[name] = SequenceData(
            sequences=scaled,
            lengths=lengths,
            labels=labels,
            account_ids=ordered,
        )

    # Save cache
    if cache_dir:
        _save_cache(results, scaler, Path(cache_dir))

    return results["train"], results["val"], results["test"], scaler


def _save_cache(
    data: Dict[str, SequenceData],
    scaler: StandardScalerPerFeature,
    cache_dir: Path,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, sd in data.items():
        np.savez_compressed(
            cache_dir / f"{name}_sequences.npz",
            sequences=sd.sequences,
            lengths=sd.lengths,
            labels=sd.labels,
        )
        # Save account IDs as JSON
        with open(cache_dir / f"{name}_account_ids.json", "w") as f:
            json.dump(sd.account_ids, f)
    scaler.save(str(cache_dir / "scaler.npz"))
    (cache_dir / "split_source.json").write_text(json.dumps({
        "split_source": "canonical_parquets",
        "detail": "account membership from data/processed/preprocessing/{train,val,test}_accounts.parquet",
    }, indent=2))
    logger.info("Temporal data cached to %s", cache_dir)


def _load_cache(cache_dir: Path) -> Tuple[SequenceData, SequenceData, SequenceData, StandardScalerPerFeature]:
    results = {}
    for name in ("train", "val", "test"):
        npz = np.load(cache_dir / f"{name}_sequences.npz")
        with open(cache_dir / f"{name}_account_ids.json") as f:
            account_ids = json.load(f)
        results[name] = SequenceData(
            sequences=npz["sequences"],
            lengths=npz["lengths"],
            labels=npz["labels"],
            account_ids=account_ids,
        )
    scaler = StandardScalerPerFeature.load(str(cache_dir / "scaler.npz"))
    return results["train"], results["val"], results["test"], scaler
