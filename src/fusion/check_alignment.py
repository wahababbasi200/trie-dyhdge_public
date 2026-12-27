"""
check_alignment.py
------------------
Verify that the semantic and temporal pipelines agree on the account universe
and the labels of every split.

Both pipelines claim to implement the same temporal 70/15/15 split, but that
was never asserted. Fusing misaligned embeddings would produce a
plausible-looking, meaningless result — so this check must pass before any
embedding export or fusion training.

Checks per split (train/val/test):
  1. Account ID sets are identical.
  2. Labels agree account-by-account.
  3. Fraud counts match.

Writes results/fusion/alignment_report.json and exits non-zero on any failure.

Usage:
    python -m src.fusion.check_alignment
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEMANTIC_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessing"
TEMPORAL_PATH = PROJECT_ROOT / "data" / "processed" / "temporal"
REPORT_PATH = PROJECT_ROOT / "results" / "fusion" / "alignment_report.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def load_semantic_split(split: str) -> pd.Series:
    """Return labels indexed by account_id for one semantic split."""
    df = pd.read_parquet(SEMANTIC_PATH / f"{split}_tokenized.parquet")
    return df["is_fraud_receiver"].astype(int)


def load_temporal_split(split: str) -> pd.Series:
    """Return labels indexed by account_id for one temporal split."""
    npz = np.load(TEMPORAL_PATH / f"{split}_sequences.npz")
    with open(TEMPORAL_PATH / f"{split}_account_ids.json") as f:
        ids = json.load(f)
    return pd.Series(npz["labels"].astype(int), index=pd.Index(ids, name="account_id"))


def check_split(split: str) -> dict:
    sem = load_semantic_split(split)
    tem = load_temporal_split(split)

    sem_ids, tem_ids = set(sem.index), set(tem.index)
    only_sem = sem_ids - tem_ids
    only_tem = tem_ids - sem_ids
    common = sem_ids & tem_ids

    # Label agreement on the common set
    sem_common = sem.loc[sorted(common)]
    tem_common = tem.loc[sorted(common)]
    n_label_mismatch = int((sem_common.values != tem_common.values).sum())

    result = {
        "n_semantic": len(sem),
        "n_temporal": len(tem),
        "n_common": len(common),
        "n_only_semantic": len(only_sem),
        "n_only_temporal": len(only_tem),
        "n_label_mismatch": n_label_mismatch,
        "fraud_semantic": int(sem.sum()),
        "fraud_temporal": int(tem.sum()),
        "sample_only_semantic": sorted(only_sem)[:5],
        "sample_only_temporal": sorted(only_tem)[:5],
        "passed": (len(only_sem) == 0 and len(only_tem) == 0 and n_label_mismatch == 0),
    }

    status = "PASS" if result["passed"] else "FAIL"
    logger.info(
        "[%s] %s  semantic=%d temporal=%d common=%d  only_sem=%d only_tem=%d  "
        "label_mismatch=%d  fraud=%d/%d",
        status, split, result["n_semantic"], result["n_temporal"],
        result["n_common"], result["n_only_semantic"], result["n_only_temporal"],
        result["n_label_mismatch"], result["fraud_semantic"], result["fraud_temporal"],
    )
    return result


def main() -> int:
    report = {split: check_split(split) for split in SPLITS}

    # Cross-split leakage: no account may appear in two different splits
    # within either pipeline.
    for source, loader in (("semantic", load_semantic_split), ("temporal", load_temporal_split)):
        ids = {s: set(loader(s).index) for s in SPLITS}
        overlaps = {
            f"{a}∩{b}": len(ids[a] & ids[b])
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        }
        report[f"{source}_cross_split_overlap"] = overlaps
        if any(overlaps.values()):
            logger.error("[FAIL] %s pipeline has cross-split account overlap: %s", source, overlaps)
        else:
            logger.info("[PASS] %s pipeline: no cross-split overlap", source)

    all_passed = (
        all(report[s]["passed"] for s in SPLITS)
        and not any(report["semantic_cross_split_overlap"].values())
        and not any(report["temporal_cross_split_overlap"].values())
    )
    report["all_passed"] = all_passed

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    logger.info("Report written → %s", REPORT_PATH)

    if not all_passed:
        logger.error("ALIGNMENT CHECK FAILED — do not export embeddings or train fusion.")
        return 1
    logger.info("ALIGNMENT CHECK PASSED — semantic and temporal splits are identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
