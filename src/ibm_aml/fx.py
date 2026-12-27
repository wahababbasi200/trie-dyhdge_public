"""
fx.py
-----
Convert IBM-AML amounts to a single reference currency.

Why this is needed
~~~~~~~~~~~~~~~~~~
Amounts arrive in 15 currencies whose unit scales differ by six orders of
magnitude, and the first version of the tokenizer pooled them into global
quantile bins. Measured on the train window, that made the `AMT_*` token
largely a restatement of *which currency* rather than *how large*:

    Bitcoin     98.2% of transactions land in AMT_VERY_LOW (its median is 0)
    Yen         44.9% in AMT_HIGH, 24.1% in AMT_VERY_HIGH
    Ruble       43.2% / 21.4%
    US Dollar   20.9% AMT_VERY_LOW, 35.1% AMT_LOW

The per-currency median amount spans a factor of 1,385,826.

The rates are recoverable, and they are fixed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1.35% of train-window transactions convert currency, which gives an implied
rate per ordered pair. Across the 89 pairs with at least 20 observations the
median coefficient of variation is **0.000481** — the generator used fixed
rates, so a rate table derived from the train window is exact rather than an
approximation. `US Dollar -> Ruble` has cv 0.000017 over 1,293 observations.

Rates are derived from the **train window only**, like every other fitted
quantity, and applied unchanged to val and test.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REFERENCE = "US Dollar"
MIN_OBSERVATIONS = 20


def pair_rates(train_txns: pd.DataFrame,
               min_observations: int = MIN_OBSERVATIONS) -> Dict[tuple, float]:
    """Median implied rate for each ordered currency pair seen converting."""
    paid = train_txns["curr_paid"].astype(str)
    recv = train_txns["curr_recv"].astype(str)
    cross = train_txns[(paid != recv).to_numpy()]
    if cross.empty:
        raise ValueError("No cross-currency transactions to derive rates from.")

    frame = pd.DataFrame({
        "src": cross["curr_paid"].astype(str).to_numpy(),
        "dst": cross["curr_recv"].astype(str).to_numpy(),
        "rate": (cross["amt_recv"] / cross["amt_paid"]).to_numpy(),
    })
    frame = frame[np.isfinite(frame["rate"]) & (frame["rate"] > 0)]
    grouped = frame.groupby(["src", "dst"])["rate"]
    stats = pd.DataFrame({"rate": grouped.median(), "n": grouped.size()})
    stats = stats[stats["n"] >= min_observations]
    return {(s, d): float(r) for (s, d), r in stats["rate"].items()}


def derive_rates(
    train_txns: pd.DataFrame,
    reference: str = REFERENCE,
    min_observations: int = MIN_OBSERVATIONS,
) -> Dict[str, float]:
    """Multiplier converting one unit of each currency into `reference`.

    Solved globally by weighted least squares in log space rather than by
    following one path through the pair graph. Every observed pair contributes
    an equation `log(rate_src) - log(rate_dst) = log(implied)`, weighted by
    how many transactions support it, with the reference pinned to 1.

    A single path is not good enough here: the generator's rate table is very
    nearly but not exactly transitive. Measured on HI-Small, direct
    `Yuan -> Bitcoin` disagrees with `Yuan -> US Dollar -> Bitcoin` by 7.9%,
    so a breadth-first chain inherits whichever discrepancy its path happened
    to cross. The least-squares fit spreads that residual over all evidence
    instead, and `rate_quality()` still reports the per-pair dispersion so the
    disagreement stays visible rather than hidden.
    """
    rates = pair_rates(train_txns, min_observations)
    if not rates:
        raise ValueError(
            f"No currency pair reached {min_observations} observations; "
            "cannot derive a rate table.")

    paid = train_txns["curr_paid"].astype(str)
    recv = train_txns["curr_recv"].astype(str)
    currencies = sorted(set(paid) | set(recv))
    if reference not in currencies:
        raise ValueError(f"Reference currency {reference!r} does not appear in the data.")

    # Connectivity: a currency with no usable pair cannot be placed at all.
    adjacency: Dict[str, set] = {c: set() for c in currencies}
    for src, dst in rates:
        adjacency[src].add(dst)
        adjacency[dst].add(src)
    seen, queue = {reference}, deque([reference])
    while queue:
        for neighbour in adjacency[queue.popleft()]:
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    missing = sorted(set(currencies) - seen)
    if missing:
        raise ValueError(
            f"No conversion path to {reference} for {missing}. Lower "
            "min_observations or extend the reference set deliberately.")

    counts = _pair_counts(train_txns, min_observations)
    index = {c: i for i, c in enumerate(currencies)}
    rows, targets, weights = [], [], []
    for (src, dst), rate in rates.items():
        row = np.zeros(len(currencies))
        row[index[src]] = 1.0
        row[index[dst]] = -1.0
        rows.append(row)
        targets.append(np.log(rate))
        weights.append(np.sqrt(counts[(src, dst)]))
    # Pin the reference. Weighted heavily so it is satisfied exactly.
    anchor = np.zeros(len(currencies))
    anchor[index[reference]] = 1.0
    rows.append(anchor)
    targets.append(0.0)
    weights.append(1e6)

    design = np.asarray(rows) * np.asarray(weights)[:, None]
    observed = np.asarray(targets) * np.asarray(weights)
    solution, *_ = np.linalg.lstsq(design, observed, rcond=None)
    table = {c: float(np.exp(solution[index[c]])) for c in currencies}
    table[reference] = 1.0

    logger.info("Solved FX rates to %s for %d currencies from %d pairs "
                "(%d train transactions)", reference, len(table), len(rates),
                len(train_txns))
    return table


def _pair_counts(train_txns: pd.DataFrame, min_observations: int) -> Dict[tuple, int]:
    paid = train_txns["curr_paid"].astype(str)
    recv = train_txns["curr_recv"].astype(str)
    cross = train_txns[(paid != recv).to_numpy()]
    frame = pd.DataFrame({
        "src": cross["curr_paid"].astype(str).to_numpy(),
        "dst": cross["curr_recv"].astype(str).to_numpy(),
        "rate": (cross["amt_recv"] / cross["amt_paid"]).to_numpy(),
    })
    frame = frame[np.isfinite(frame["rate"]) & (frame["rate"] > 0)]
    sizes = frame.groupby(["src", "dst"]).size()
    return {(s, d): int(n) for (s, d), n in sizes.items() if n >= min_observations}


def rate_quality(train_txns: pd.DataFrame,
                 min_observations: int = MIN_OBSERVATIONS) -> pd.DataFrame:
    """Per-pair dispersion, so the fixed-rate assumption can be checked rather
    than assumed. A near-zero coefficient of variation means the generator used
    a constant rate and the derived table is exact."""
    paid = train_txns["curr_paid"].astype(str)
    recv = train_txns["curr_recv"].astype(str)
    cross = train_txns[(paid != recv).to_numpy()]
    frame = pd.DataFrame({
        "pair": (cross["curr_paid"].astype(str) + " -> "
                 + cross["curr_recv"].astype(str)).to_numpy(),
        "rate": (cross["amt_recv"] / cross["amt_paid"]).to_numpy(),
    })
    grouped = frame.groupby("pair")["rate"]
    out = pd.DataFrame({"n": grouped.size(), "median": grouped.median(),
                        "cv": grouped.std() / grouped.mean()})
    return out[out["n"] >= min_observations].sort_values("n", ascending=False)


def to_reference(df: pd.DataFrame, rates: Dict[str, float],
                 column: str = "amt_paid",
                 currency_column: str = "curr_paid") -> np.ndarray:
    """Convert `column` into the reference currency. Unknown currencies are an
    error: silently leaving them unconverted would reintroduce the scale mix."""
    currencies = df[currency_column].astype(str).to_numpy()
    unknown = set(np.unique(currencies)) - set(rates)
    if unknown:
        raise ValueError(f"No FX rate for {sorted(unknown)}; re-derive the table.")
    multipliers = np.array([rates[c] for c in currencies], dtype=np.float64)
    return df[column].to_numpy(np.float64) * multipliers


def save_rates(rates: Dict[str, float], path: Path,
               reference: str = REFERENCE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"reference": reference, "fitted_on": "train window only",
         "rates": dict(sorted(rates.items()))}, indent=2))
    logger.info("FX rates -> %s", path)


def load_rates(path: Path) -> Dict[str, float]:
    return json.loads(Path(path).read_text())["rates"]
