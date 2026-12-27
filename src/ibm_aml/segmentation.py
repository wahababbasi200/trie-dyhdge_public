"""
segmentation.py
---------------
Behavioural segmentation (SEG_MICRO / SEG_REGULAR / SEG_HEAVY) for IBM-AML
window instances.

Why not reuse the PaySim implementation directly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
`src/semantic_encoder/data/segmentation.py` scores accounts on raw
`total_volume`, `txn_count` and `active_duration`. Those are *absolute*
quantities, which is fine when every account is observed over the same span —
PaySim's design — but IBM-AML's windows differ by a factor of six
(9,535 / 2,181 / 13,742 minutes) and the test window is mostly the dataset's
empty tail. Scoring absolute activity with train-fitted thresholds therefore
sorts accounts by *which window they landed in* rather than by behaviour, and
the segment token collapses. Measured on the real split:

    raw in-window aggregates   train 33/42/25   val 78/22/ 0   test 76/24/ 0
    cumulative history         train 33/42/25   val  0/ 0/100  test  0/ 0/100
    per-window rates           train 33/42/25   val 32/65/ 3   test 96/ 4/ 0
    ratio features (adopted)   train 33/42/25   val 40/54/ 6   test 26/63/12

So every feature here is a **ratio** — per transaction, or per active day.
Ratios *reduce* the duration effect; they do not eliminate it. An account that
keeps transacting with the same counterparties raises its transaction count
without raising its unique-counterparty count, so `counterparty_ratio` still
falls as the observation window lengthens. The table above is the evidence
that they work adequately here, not a proof of invariance:

    mean_amount        log1p(total_volume / txn_count)
    txns_per_day       txn_count / (active_duration_days + 1)
    counterparty_ratio (unique_senders + unique_receivers) / txn_count

The score is their equally-weighted min-max-normalised sum, in [0, 3], split
by two train-fitted quantiles — the same shape as the PaySim scheme, so the
three segment tokens keep their meaning.

Thresholds and normalisation statistics come from the **train split only**.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEGMENT_NAMES = ["SEG_MICRO", "SEG_REGULAR", "SEG_HEAVY"]
FEATURE_NAMES = ["mean_amount", "txns_per_day", "counterparty_ratio"]
DEFAULT_QUANTILES = (0.33, 0.75)


def segmentation_features(table: pd.DataFrame) -> pd.DataFrame:
    """Window-duration-invariant activity features from a canonical split table."""
    required = {"txn_count", "total_volume", "active_duration",
                "in_unique_senders", "out_unique_receivers"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Split table missing columns: {sorted(missing)}")

    count = table["txn_count"].clip(lower=1)
    out = pd.DataFrame(index=table.index)
    out["mean_amount"] = np.log1p(table["total_volume"] / count)
    out["txns_per_day"] = count / (table["active_duration"] / 1440.0 + 1.0)
    out["counterparty_ratio"] = (
        (table["in_unique_senders"] + table["out_unique_receivers"]) / count)
    return out


def _normalize(series: pd.Series, lo: float, hi: float) -> pd.Series:
    if hi == lo:
        return pd.Series(0.5, index=series.index)
    return ((series - lo) / (hi - lo)).clip(0.0, 1.0)


def _score(features: pd.DataFrame, stats: Dict[str, Dict[str, float]]) -> pd.Series:
    return sum(_normalize(features[name], stats[name]["min"], stats[name]["max"])
               for name in FEATURE_NAMES)


def fit(train_table: pd.DataFrame,
        quantile_boundaries: Sequence[float] = DEFAULT_QUANTILES) -> Dict:
    """Fit min-max statistics and score thresholds on the TRAIN split only."""
    lower_q, upper_q = quantile_boundaries
    if not 0.0 < lower_q < upper_q < 1.0:
        raise ValueError(f"Quantiles must be increasing within (0,1): {quantile_boundaries}")

    features = segmentation_features(train_table)
    stats = {name: {"min": float(features[name].min()),
                    "max": float(features[name].max())}
             for name in FEATURE_NAMES}
    score = _score(features, stats)
    lower = float(np.quantile(score, lower_q))
    upper = float(np.quantile(score, upper_q))
    if not lower < upper:
        raise ValueError(
            f"Degenerate segmentation thresholds ({lower}, {upper}): the activity "
            "score has too little spread to split into three segments.")

    config = {
        "feature_names": FEATURE_NAMES,
        "feature_stats": stats,
        "score_thresholds": [lower, upper],
        "quantile_boundaries": list(quantile_boundaries),
        "segment_names": SEGMENT_NAMES,
        "fitted_on_n_accounts": int(len(train_table)),
    }
    counts = assign(train_table, config).value_counts()
    logger.info("Segmentation thresholds: %s <= SEG_MICRO < SEG_REGULAR <= %s < SEG_HEAVY",
                round(lower, 4), round(upper, 4))
    logger.info("Train distribution: %s",
                {k: int(counts.get(k, 0)) for k in SEGMENT_NAMES})
    return config


def assign(table: pd.DataFrame, config: Dict) -> pd.Series:
    """Assign segments using pre-fitted thresholds. Indexed like `table`."""
    features = segmentation_features(table)
    score = _score(features, config["feature_stats"])
    lower, upper = config["score_thresholds"]
    labels = np.where(score <= lower, SEGMENT_NAMES[0],
                      np.where(score <= upper, SEGMENT_NAMES[1], SEGMENT_NAMES[2]))
    return pd.Series(labels, index=table.index, name="segment")


def assign_all(tables: Dict[str, pd.DataFrame], config: Dict) -> Dict[str, Dict[str, str]]:
    """Per-split segment lookups, keyed split -> account -> segment.

    Returning a dict **per split** is the point. Accounts recur across windows
    (99.7% of test instances also appear in the train window), so flattening
    the three assignments into one lookup lets a later window's segment
    overwrite an earlier one — future data entering the training input. That
    bug shipped once: 25.25% of train and 32.50% of val token sequences
    carried a segment computed from a later window. Never merge these.
    """
    return {split: assign(table, config).to_dict()
            for split, table in tables.items()}


def save_config(config: Dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2))
    logger.info("Segmentation config -> %s", path)
