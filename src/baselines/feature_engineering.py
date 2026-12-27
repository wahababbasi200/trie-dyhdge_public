"""
feature_engineering.py
---------------------
Aggregate per-transaction temporal sequences (12-d) into per-account
feature vectors for tabular ML baselines (XGBoost, Logistic Regression).

Uses the same cached .npz files from data/processed/temporal/ that the
BiLSTM consumes, ensuring identical data splits and preprocessing.

Feature groups:
  A. Statistical aggregates: mean/std/min/max/last for each of 12 features (60)
  B. Structural features: txn_count, pct_transfer, velocity, etc. (~10)
  C. Distributional features: skewness/kurtosis of amount (~5)
  Total: ~75 features per account
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "temporal"

# Kept for backwards compatibility: PaySim's 12-d vector. New code should read
# names from the dataset spec instead, since IBM-AML's vector is 31-d with
# entirely different meanings per position.
from src import datasets as _datasets

RAW_FEATURE_NAMES = list(_datasets.PAYSIM_FEATURE_NAMES)

STAT_NAMES = ["mean", "std", "min", "max", "last"]

# The B-block features are computed from named roles rather than hardcoded
# dimension indices, because dimension 8 is `type_is_transfer` in PaySim and
# `day_of_week` in IBM-AML. Slot order is preserved per dataset so a published
# feature matrix keeps its column meanings.
#
# kinds: "count"         number of transactions
#        "concentration" max |amount| / sum |amount|
#        "velocity"      transactions per unit of elapsed time
#        "std_since_prev" regularity of the inter-transaction gap
#        "range"         max(amount) - min(amount)
#        "mean"/"max"/"last"  that statistic of the named feature
STRUCTURAL_SPECS = {
    "paysim": (
        ("txn_count", "count", None),
        ("pct_transfer", "mean", "type_is_transfer"),
        ("max_drain_ratio", "max", "drain_ratio"),
        ("scaled_amount_concentration", "concentration", None),
        ("txn_velocity", "velocity", None),
        ("mean_balance_delta_org", "mean", "balance_delta_org"),
        ("mean_balance_delta_dest", "mean", "balance_delta_dest"),
        ("time_regularity_std", "std_since_prev", None),
        ("scaled_amount_range", "range", None),
        ("last_drain_ratio", "last", "drain_ratio"),
    ),
    # IBM-AML has no balances and no TRANSFER/CASH_OUT split. The analogues
    # are the behaviours that dataset does expose: which direction the account
    # was on, whether money crossed a bank or a currency, and self-dealing.
    "ibm_aml": (
        ("txn_count", "count", None),
        ("pct_received", "mean", "direction_is_receive"),
        ("pct_cross_bank", "mean", "cross_bank"),
        ("scaled_amount_concentration", "concentration", None),
        ("txn_velocity", "velocity", None),
        ("pct_self_loop", "mean", "self_loop"),
        ("pct_currency_mismatch", "mean", "currency_mismatch"),
        ("time_regularity_std", "std_since_prev", None),
        ("scaled_amount_range", "range", None),
        ("last_amount", "last", "log_amount_usd"),
    ),
}

# Which feature plays each universal role.
ROLE_FEATURES = {
    "paysim": {"amount": "log_amount", "time_position": "day_in_sim",
               "time_since_prev": "time_since_prev"},
    "ibm_aml": {"amount": "log_amount_usd", "time_position": "time_in_window",
                "time_since_prev": "log_time_since_prev"},
}


@dataclass
class BaselineData:
    """Container for baseline feature matrices and labels."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]


def feature_names_for(dataset: str = "paysim") -> List[str]:
    """Raw per-timestep feature names for a dataset, read from its cache."""
    if dataset == "paysim":
        return list(RAW_FEATURE_NAMES)
    return _datasets.get(dataset).feature_names


def _aggregate_sequences(sequences: np.ndarray, lengths: np.ndarray,
                         dataset: str = "paysim") -> np.ndarray:
    """
    Compute statistical aggregates over valid timesteps for each account.
    Vectorized implementation for performance (~500K accounts in <30s).

    Parameters
    ----------
    sequences : (n_accounts, max_txns, 12) padded sequences
    lengths : (n_accounts,) actual sequence lengths

    Returns
    -------
    features : (n_accounts, n_features) aggregated feature matrix
    """
    n_accounts, max_txns, n_dims = sequences.shape
    lengths = lengths.astype(np.int32)

    # Build mask: (n_accounts, max_txns) — True for valid timesteps
    timestep_indices = np.arange(max_txns)[None, :]  # (1, max_txns)
    mask = timestep_indices < lengths[:, None]  # (n_accounts, max_txns)
    mask_3d = mask[:, :, None]  # (n_accounts, max_txns, 1) for broadcasting

    # Replace padded values with NaN for masked aggregation
    masked_seqs = np.where(mask_3d, sequences, np.nan)

    # --- A. Statistical aggregates (5 stats x 12 dims = 60 features) ---
    with np.errstate(all="ignore"):
        feat_mean = np.nanmean(masked_seqs, axis=1)  # (n, 12)
        feat_std = np.nanstd(masked_seqs, axis=1, ddof=0)  # (n, 12)
        feat_min = np.nanmin(masked_seqs, axis=1)  # (n, 12)
        feat_max = np.nanmax(masked_seqs, axis=1)  # (n, 12)

    # "Last" value: the value at position (length-1) for each account
    # Use advanced indexing: for each account i, get sequences[i, lengths[i]-1, :]
    last_idx = np.maximum(lengths - 1, 0)
    feat_last = sequences[np.arange(n_accounts), last_idx, :]  # (n, 12)

    # Interleave: for each dim d, output [mean_d, std_d, min_d, max_d, last_d]
    stat_features = np.empty((n_accounts, n_dims * 5), dtype=np.float32)
    for d in range(n_dims):
        stat_features[:, d*5 + 0] = feat_mean[:, d]
        stat_features[:, d*5 + 1] = feat_std[:, d]
        stat_features[:, d*5 + 2] = feat_min[:, d]
        stat_features[:, d*5 + 3] = feat_max[:, d]
        stat_features[:, d*5 + 4] = feat_last[:, d]

    # Handle zero-length sequences (set all stats to 0)
    zero_mask = lengths == 0
    stat_features[zero_mask] = 0.0

    # --- B. Structural features (10 features) ---
    names = feature_names_for(dataset)
    index = {name: i for i, name in enumerate(names)}
    roles = ROLE_FEATURES[dataset]
    amount_dim = index[roles["amount"]]
    time_dim = index[roles["time_position"]]
    since_prev_dim = index[roles["time_since_prev"]]

    specs = STRUCTURAL_SPECS[dataset]
    struct_features = np.zeros((n_accounts, len(specs)), dtype=np.float32)
    has_txns = lengths > 0
    has_multi = lengths > 1

    # amount concentration: max_abs_amount / sum_abs_amount
    abs_amounts = np.abs(np.where(mask, masked_seqs[:, :, amount_dim], 0.0))
    sum_abs = np.sum(abs_amounts, axis=1)
    max_abs = np.max(abs_amounts, axis=1)

    # transaction velocity: txn_count / elapsed span of the history
    first_t = sequences[:, 0, time_dim]
    last_t = sequences[np.arange(n_accounts), last_idx, time_dim]
    time_span = last_t - first_t

    stat_arrays = {"mean": feat_mean, "max": feat_max, "last": feat_last,
                   "min": feat_min, "std": feat_std}

    for slot, (name, kind, source) in enumerate(specs):
        if kind == "count":
            struct_features[:, slot] = lengths.astype(np.float32)
        elif kind == "concentration":
            struct_features[has_txns, slot] = (
                max_abs[has_txns] / (sum_abs[has_txns] + 1e-8))
        elif kind == "velocity":
            struct_features[has_multi, slot] = (
                lengths[has_multi] / (time_span[has_multi] + 1e-8))
            struct_features[~has_multi & has_txns, slot] = 1.0
        elif kind == "std_since_prev":
            struct_features[has_multi, slot] = feat_std[has_multi, since_prev_dim]
        elif kind == "range":
            struct_features[has_txns, slot] = (
                feat_max[has_txns, amount_dim] - feat_min[has_txns, amount_dim])
        elif kind in stat_arrays:
            struct_features[has_txns, slot] = stat_arrays[kind][has_txns, index[source]]
        else:
            raise ValueError(f"Unknown structural feature kind {kind!r} for {name!r}")

    # --- C. Distributional features (4 features, over the amount) ---
    dist_features = np.zeros((n_accounts, 4), dtype=np.float32)
    amt_dim = amount_dim

    # For accounts with >=4 transactions: full distributional stats
    has_4plus = lengths >= 4
    has_2plus = (lengths >= 2) & ~has_4plus

    if has_4plus.any():
        for i in np.where(has_4plus)[0]:
            amt_vals = sequences[i, :lengths[i], amt_dim]
            dist_features[i, 0] = sp_stats.skew(amt_vals)
            dist_features[i, 1] = sp_stats.kurtosis(amt_vals)
            q25, q75 = np.percentile(amt_vals, [25, 75])
            dist_features[i, 2] = q75 - q25
            mean_v = np.mean(amt_vals)
            std_v = np.std(amt_vals, ddof=0)
            dist_features[i, 3] = std_v / (np.abs(mean_v) + 1e-8)

    if has_2plus.any():
        for i in np.where(has_2plus)[0]:
            amt_vals = sequences[i, :lengths[i], amt_dim]
            dist_features[i, 0] = sp_stats.skew(amt_vals)
            dist_features[i, 2] = np.max(amt_vals) - np.min(amt_vals)
            mean_v = np.mean(amt_vals)
            std_v = np.std(amt_vals, ddof=0)
            dist_features[i, 3] = std_v / (np.abs(mean_v) + 1e-8)

    # Concatenate all feature groups
    features = np.concatenate([stat_features, struct_features, dist_features], axis=1)

    # Final NaN/Inf cleanup
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features


def get_feature_names(dataset: str = "paysim") -> List[str]:
    """Return ordered feature names for interpretability / SHAP."""
    names = []

    # A. Statistical aggregates
    for feat in feature_names_for(dataset):
        for stat in STAT_NAMES:
            names.append(f"{feat}_{stat}")

    # B. Structural features
    names.extend([name for name, _, _ in STRUCTURAL_SPECS[dataset]])

    # C. Distributional features
    # Named for what they are computed on. These statistics are taken over the
    # STANDARDISED log amount, not over money, so "concentration" is not a
    # share of monetary value and "dispersion" is not a coefficient of
    # variation of currency. They remain legitimate predictors; the old names
    # invited a financial reading that SHAP narration would have got wrong.
    names.extend([
        "scaled_amount_skewness",
        "scaled_amount_kurtosis",
        "scaled_amount_iqr",
        "scaled_amount_dispersion",
    ])

    return names


def load_split(split_name: str, dataset: str = "paysim"
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load cached sequences, lengths, and labels for a given split.

    Returns
    -------
    sequences : (n_accounts, 30, 12)
    lengths : (n_accounts,)
    labels : (n_accounts,)
    """
    cache_dir = CACHE_DIR if dataset == "paysim" else _datasets.get(dataset).temporal_cache
    npz_path = cache_dir / f"{split_name}_sequences.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Cached sequences not found at {npz_path}. "
            "Run temporal encoder data preparation first."
        )

    data = np.load(npz_path)
    sequences = data["sequences"]
    lengths = data["lengths"]
    labels = data["labels"]

    logger.info(
        "Loaded %s: %d accounts, %d fraud (%.2f%%)",
        split_name, len(labels), int(labels.sum()),
        100 * labels.mean()
    )
    return sequences, lengths, labels


def prepare_baseline_data(cache_features: bool = True,
                          dataset: str = "paysim") -> BaselineData:
    """
    Load cached temporal sequences and aggregate into tabular features.

    Parameters
    ----------
    cache_features : bool
        If True, save/load aggregated features to avoid recomputation.

    Returns
    -------
    BaselineData with feature matrices and labels for all splits.
    """
    feature_names = get_feature_names(dataset)
    cache_dir = CACHE_DIR if dataset == "paysim" else _datasets.get(dataset).temporal_cache
    cache_path = cache_dir / "baseline_features.npz"
    if dataset != 'paysim':
        # Derived feature caches must travel with this experiment, not mutate
        # the immutable input generation or reuse an older feature definition.
        from src.provenance import prepare_run, json_hash
        cache_dir = _datasets.get(dataset).results_root / 'baselines' / 'features'
        prepare_run(cache_dir, dataset, {'feature_code': json_hash(Path(__file__).read_text(encoding='utf-8'))})
        cache_path = cache_dir / 'baseline_features.npz'

    # Try loading cached aggregated features
    if cache_features and cache_path.exists():
        logger.info("Loading cached baseline features from %s", cache_path)
        cached = np.load(cache_path)
        return BaselineData(
            X_train=cached["X_train"],
            y_train=cached["y_train"],
            X_val=cached["X_val"],
            y_val=cached["y_val"],
            X_test=cached["X_test"],
            y_test=cached["y_test"],
            feature_names=feature_names,
        )

    # Compute from raw sequences
    logger.info("Computing baseline features from temporal sequences...")

    splits = {}
    for split_name in ["train", "val", "test"]:
        sequences, lengths, labels = load_split(split_name, dataset)
        logger.info("Aggregating %s features (%d accounts)...", split_name, len(labels))
        X = _aggregate_sequences(sequences, lengths, dataset)
        splits[split_name] = (X, labels)
        logger.info("  -> %s feature matrix shape: %s", split_name, X.shape)

    # Validate feature count
    expected = len(feature_names)
    actual = splits["train"][0].shape[1]
    assert actual == expected, (
        f"Feature count mismatch: got {actual}, expected {expected}. "
        f"Check feature_engineering.py aggregation logic."
    )

    # Replace any NaN/Inf with 0
    for split_name in ["train", "val", "test"]:
        X, labels = splits[split_name]
        nan_count = np.isnan(X).sum()
        inf_count = np.isinf(X).sum()
        if nan_count > 0 or inf_count > 0:
            logger.warning(
                "%s: replacing %d NaN and %d Inf values with 0",
                split_name, nan_count, inf_count
            )
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            splits[split_name] = (X, labels)

    # Cache for future runs
    if cache_features:
        logger.info("Caching baseline features to %s", cache_path)
        np.savez_compressed(
            cache_path,
            X_train=splits["train"][0],
            y_train=splits["train"][1],
            X_val=splits["val"][0],
            y_val=splits["val"][1],
            X_test=splits["test"][0],
            y_test=splits["test"][1],
        )

    return BaselineData(
        X_train=splits["train"][0],
        y_train=splits["train"][1],
        X_val=splits["val"][0],
        y_val=splits["val"][1],
        X_test=splits["test"][0],
        y_test=splits["test"][1],
        feature_names=feature_names,
    )
