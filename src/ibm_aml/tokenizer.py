"""
tokenizer.py
------------
Semantic-encoder input for IBM-AML: each account-window instance becomes a
token sequence, the same "account history as a sentence" idea the PaySim
encoder uses, re-derived for the fields this dataset actually has.

What changes from PaySim's 34-token vocabulary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
IBM-AML carries **no balance columns**, so the seven BAL_* tokens — including
BAL_EXACT_DEBIT, the single most discriminative PaySim token — have no
counterpart and are dropped rather than faked. In their place the dataset
offers information PaySim never had: a seven-value payment format, a separate
received/paid currency pair, and explicit bank identifiers. That gives:

    special   6   [CLS] [SEP] [PAD] [MASK] [ACCT] [TXN]
    segment   3   SEG_MICRO / SEG_REGULAR / SEG_HEAVY   (fitted, see segmentation)
    role      2   ROLE_RECEIVED / ROLE_SENT
    format    7   FMT_ACH … FMT_WIRE
    amount    5   AMT_VERY_LOW … AMT_VERY_HIGH          (train-fitted quantiles)
    time      4   TIME_LATE_NIGHT … TIME_EVENING
    day       2   DAY_WEEKDAY / DAY_WEEKEND
    frequency 3   FREQ_LOW / FREQ_MEDIUM / FREQ_HIGH    (train-fitted quantiles)
    currency  2   CUR_SAME / CUR_MISMATCH
    bank      2   BANK_SAME / BANK_CROSS
                 = 36 tokens

Nine tokens per transaction against PaySim's eight:

    [TXN] <ROLE> <FMT> <AMT> <TIME> <DAY> <FREQ> <CUR> <BANK>

so a sequence is `[CLS] [ACCT] <SEG> …9k… [SEP]` = 4 + 9k tokens, 274 at the
30-transaction cap.

Both directions, deliberately
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
PaySim built each sequence from incoming transactions only, which cost nothing
because 99.5% of its fraud receivers were single-use mules. IBM-AML accounts
transact in both directions and forwarding is exactly what laundering looks
like, so a sequence carries both and marks each transaction with ROLE_RECEIVED
or ROLE_SENT.

Leakage rules (binding)
~~~~~~~~~~~~~~~~~~~~~~~
Quantile thresholds are fitted on the **train window only**. An instance's
history is every transaction at or before **its own window end** — the same
information-availability rule the graph snapshots use — truncated to the most
recent `max_transactions`.

Everything is vectorised: PaySim's row-at-a-time `tokenize_transaction` would
take hours over 5.08M rows.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SPECIAL_TOKENS = ["[CLS]", "[SEP]", "[PAD]", "[MASK]", "[ACCT]", "[TXN]"]
SEGMENT_TOKENS = ["SEG_MICRO", "SEG_REGULAR", "SEG_HEAVY"]
ROLE_TOKENS = ["ROLE_RECEIVED", "ROLE_SENT"]
FORMAT_TOKENS = ["FMT_ACH", "FMT_BITCOIN", "FMT_CASH", "FMT_CHEQUE",
                 "FMT_CREDIT_CARD", "FMT_REINVESTMENT", "FMT_WIRE"]
AMOUNT_TOKENS = ["AMT_VERY_LOW", "AMT_LOW", "AMT_MEDIUM", "AMT_HIGH", "AMT_VERY_HIGH"]
TIME_TOKENS = ["TIME_LATE_NIGHT", "TIME_MORNING", "TIME_AFTERNOON", "TIME_EVENING"]
DAY_TOKENS = ["DAY_WEEKDAY", "DAY_WEEKEND"]
FREQ_TOKENS = ["FREQ_LOW", "FREQ_MEDIUM", "FREQ_HIGH"]
CURRENCY_TOKENS = ["CUR_SAME", "CUR_MISMATCH"]
BANK_TOKENS = ["BANK_SAME", "BANK_CROSS"]

VOCAB: List[str] = list(dict.fromkeys(
    SPECIAL_TOKENS + SEGMENT_TOKENS + ROLE_TOKENS + FORMAT_TOKENS + AMOUNT_TOKENS
    + TIME_TOKENS + DAY_TOKENS + FREQ_TOKENS + CURRENCY_TOKENS + BANK_TOKENS))

TOKENS_PER_TXN = 9
MAX_TRANSACTIONS = 30
DEFAULT_AMOUNT_QUANTILES = [0.20, 0.50, 0.80, 0.95]
DEFAULT_FREQUENCY_QUANTILES = [0.25, 0.75]
# Minutes. IBM-AML timestamps are minute-resolution, so PaySim's 24-"step"
# lookback becomes 24 hours.
DEFAULT_FREQ_LOOKBACK_MINUTES = 24 * 60


def _format_token(values: pd.Series) -> pd.Series:
    """'Credit Card' -> 'FMT_CREDIT_CARD'. Unknown formats are a hard error:
    silently bucketing them would corrupt the vocabulary."""
    normalised = ("FMT_" + values.astype(str).str.upper()
                  .str.replace(" ", "_", regex=False)
                  .str.replace("-", "_", regex=False))
    unknown = set(normalised.unique()) - set(FORMAT_TOKENS)
    if unknown:
        raise ValueError(
            f"Unknown payment formats {sorted(unknown)}; extend FORMAT_TOKENS "
            "deliberately rather than letting the vocabulary drift.")
    return normalised


def recent_frequencies(df: pd.DataFrame, lookback: int) -> np.ndarray:
    """For each transaction, how many earlier transactions reached the same
    receiver within `lookback` minutes.

    Vectorised per receiver with searchsorted: for a sorted time array the
    count of prior entries inside the window is just the gap between two
    insertion points.
    """
    counts = np.zeros(len(df), dtype=np.int32)
    order = np.lexsort((df["t"].to_numpy(), df["dst"].to_numpy()))
    t_sorted = df["t"].to_numpy()[order]
    dst_sorted = df["dst"].to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, dst_sorted[1:] != dst_sorted[:-1]])
    ends = np.r_[starts[1:], len(dst_sorted)]
    for start, end in zip(starts, ends):
        times = t_sorted[start:end]
        # number of earlier txns with time >= t - lookback
        lo = np.searchsorted(times, times - lookback, side="left")
        idx = np.arange(len(times))
        counts[order[start:end]] = idx - lo
    return counts


AMOUNT_COLUMN = "amt_usd"


def fit_tokenizer(
    train_txns: pd.DataFrame,
    amount_quantiles: Optional[Sequence[float]] = None,
    frequency_quantiles: Optional[Sequence[float]] = None,
    freq_lookback_minutes: int = DEFAULT_FREQ_LOOKBACK_MINUTES,
) -> Dict:
    """Fit amount and frequency thresholds on the TRAIN WINDOW only.

    `train_txns` must already be restricted to transactions at or before the
    train window end, and must carry `amt_usd` — amounts converted to the
    reference currency by `src/ibm_aml/fx.py`. Binning raw amounts pooled
    across 15 currencies made AMT_* a proxy for currency identity (Bitcoin
    98.2% AMT_VERY_LOW, Yen 44.9% AMT_HIGH) rather than a measure of size.
    """
    if AMOUNT_COLUMN not in train_txns.columns:
        raise ValueError(
            f"Expected a '{AMOUNT_COLUMN}' column. Convert amounts first:\n"
            "    rates = fx.derive_rates(train_txns)\n"
            "    df['amt_usd'] = fx.to_reference(df, rates)")
    amount_quantiles = list(amount_quantiles or DEFAULT_AMOUNT_QUANTILES)
    frequency_quantiles = list(frequency_quantiles or DEFAULT_FREQUENCY_QUANTILES)
    if len(amount_quantiles) != 4:
        raise ValueError("Need exactly 4 amount quantile boundaries")
    if len(frequency_quantiles) != 2:
        raise ValueError("Need exactly 2 frequency quantile boundaries")

    amounts = train_txns[AMOUNT_COLUMN].to_numpy()
    amount_thresholds = [float(np.quantile(amounts, q)) for q in amount_quantiles]
    freqs = recent_frequencies(train_txns, freq_lookback_minutes)
    freq_thresholds = [float(np.quantile(freqs, q)) for q in frequency_quantiles]

    logger.info("Amount thresholds %s -> %s", amount_quantiles,
                [round(v, 2) for v in amount_thresholds])
    logger.info("Frequency thresholds %s -> %s (lookback %d min)",
                frequency_quantiles, freq_thresholds, freq_lookback_minutes)
    return {
        "vocab": VOCAB,
        "vocab_size": len(VOCAB),
        "tokens_per_txn": TOKENS_PER_TXN,
        "amount_thresholds": amount_thresholds,
        "amount_quantiles": amount_quantiles,
        "amount_column": AMOUNT_COLUMN,
        "amount_currency": "reference (see fx_rates.json)",
        "freq_thresholds": freq_thresholds,
        "frequency_quantiles": frequency_quantiles,
        "freq_lookback_minutes": freq_lookback_minutes,
        "fitted_on_n_transactions": int(len(train_txns)),
    }


def tokenize_transactions(df: pd.DataFrame, thresholds: Dict) -> pd.DataFrame:
    """Add the seven per-transaction token columns, vectorised over all rows.

    Returns a new frame with src/dst/t plus token columns; the caller groups
    it into per-account sequences.
    """
    amt = thresholds["amount_thresholds"]
    freq = thresholds["freq_thresholds"]

    out = pd.DataFrame(index=df.index)
    out["src"] = df["src"]
    out["dst"] = df["dst"]
    out["t"] = df["t"]

    if AMOUNT_COLUMN not in df.columns:
        raise ValueError(f"Expected a '{AMOUNT_COLUMN}' column; see fit_tokenizer.")
    out["tok_fmt"] = _format_token(df["fmt"])
    out["tok_amt"] = pd.Categorical.from_codes(
        np.searchsorted(np.asarray(amt), df[AMOUNT_COLUMN].to_numpy(), side="right"),
        categories=AMOUNT_TOKENS).astype(str)

    hour = df["ts"].dt.hour.to_numpy()
    out["tok_time"] = pd.Categorical.from_codes(
        np.digitize(hour, [6, 12, 18]), categories=TIME_TOKENS).astype(str)
    out["tok_day"] = np.where(df["ts"].dt.dayofweek.to_numpy() < 5,
                              "DAY_WEEKDAY", "DAY_WEEKEND")

    counts = recent_frequencies(df, thresholds["freq_lookback_minutes"])
    out["tok_freq"] = np.where(
        counts <= freq[0], "FREQ_LOW",
        np.where(counts <= freq[1], "FREQ_MEDIUM", "FREQ_HIGH"))

    out["tok_cur"] = np.where(
        df["curr_recv"].astype(str).to_numpy() == df["curr_paid"].astype(str).to_numpy(),
        "CUR_SAME", "CUR_MISMATCH")
    out["tok_bank"] = np.where(
        df["from_bank"].astype(str).to_numpy() == df["to_bank"].astype(str).to_numpy(),
        "BANK_SAME", "BANK_CROSS")
    return out


def build_sequences(
    tokenized: pd.DataFrame,
    account_ids: Sequence[str],
    segments: Dict[str, str],
    window_end: int,
    max_transactions: int = MAX_TRANSACTIONS,
) -> Dict[str, List[str]]:
    """Assemble one token sequence per account instance.

    History is every transaction at or before `window_end` in which the
    account takes part, most recent `max_transactions` kept, oldest first.
    """
    history = tokenized[tokenized["t"] <= window_end]
    wanted = pd.Index(pd.unique(np.asarray(account_ids, dtype=object)))

    token_cols = ["tok_fmt", "tok_amt", "tok_time", "tok_day",
                  "tok_freq", "tok_cur", "tok_bank"]
    # A self-transaction is one event, not two: emitting it as both
    # ROLE_RECEIVED and ROLE_SENT would burn two of the 30 history slots on the
    # same transaction and disagree with the graph, which holds it as a single
    # edge. It is kept on the received side, matching the receiver-side label.
    self_loop = history["src"] == history["dst"]
    received = history[history["dst"].isin(wanted)].assign(
        account=lambda d: d["dst"], tok_role="ROLE_RECEIVED")
    sent = history[history["src"].isin(wanted) & ~self_loop].assign(
        account=lambda d: d["src"], tok_role="ROLE_SENT")
    both = pd.concat([received, sent], ignore_index=True)
    both = both.sort_values(["account", "t"], kind="stable")

    # Recency truncation: keep the last max_transactions per account.
    position_from_end = both.groupby("account", observed=True).cumcount(ascending=False)
    both = both[position_from_end < max_transactions]

    ordered = ["tok_role", "tok_fmt", "tok_amt", "tok_time", "tok_day",
               "tok_freq", "tok_cur", "tok_bank"]
    interleaved = both[ordered].to_numpy(dtype=object)
    txn_tokens = np.empty((len(both), TOKENS_PER_TXN), dtype=object)
    txn_tokens[:, 0] = "[TXN]"
    txn_tokens[:, 1:] = interleaved
    flat = txn_tokens.reshape(-1).tolist()

    accounts = both["account"].to_numpy()
    sequences: Dict[str, List[str]] = {}
    if len(accounts):
        starts = np.flatnonzero(np.r_[True, accounts[1:] != accounts[:-1]])
        ends = np.r_[starts[1:], len(accounts)]
        for start, end in zip(starts, ends):
            account = accounts[start]
            sequences[account] = (
                ["[CLS]", "[ACCT]", segments.get(account, "SEG_MICRO")]
                + flat[start * TOKENS_PER_TXN:end * TOKENS_PER_TXN]
                + ["[SEP]"])

    # An instance always receives at least once inside its window, so an empty
    # history means the inputs disagree — fail rather than emit a stub.
    missing = [a for a in wanted if a not in sequences]
    if missing:
        raise ValueError(
            f"{len(missing)} accounts have no transactions at or before "
            f"window_end={window_end} (e.g. {missing[:3]}). The split table and "
            "the transaction file disagree.")
    return sequences


def save_tokenizer_config(thresholds: Dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(thresholds, indent=2))
    logger.info("Tokenizer config -> %s", path)
