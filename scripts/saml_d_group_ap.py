r"""
saml_d_group_ap.py
------------------
Exploratory, not registered. Average precision of each SAML-D model on one typology group at a
time: the group's positives against all negatives, the other positives dropped. Unlike recall in
the top 1,000 (a fixed budget that the groups share), this reads the whole ranking, so it shows
where in the ranking each model places each group. Mean and SD over the five seeds, val and test.

Groups: behavioural change (2 typologies) and structures (15), as in src/saml_d/fusion.py.

Usage:
    .\.venv310\Scripts\python.exe scripts/saml_d_group_ap.py --results D:/trie-dyhdge/results \
        --inputs D:/trie-dyhdge/data/processed/saml_d/v1 --out results/analysis/saml_d_v2_review_2026-11-20
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.saml_d.fusion import typology_group  # noqa: E402

SEEDS = (42, 123, 456, 256, 789)
MODELS = ("S", "T", "G", "ST", "SG", "TG", "STG", "xgb_hop", "xgb_own", "xgb_w30")


def group_ap(scores, labels, groups, group):
    keep = (labels == 0) | (groups == group)
    return float(average_precision_score(labels[keep], scores[keep]))


def run(results, inputs):
    meta = pd.read_parquet(Path(inputs) / "typology.parquet").set_index("sample_id")
    rows = []
    for version in ("v1", "v2"):
        scope = Path(results) / "saml_d" / f"three_view_{version}"
        for model in MODELS:
            kind = "baselines" if model.startswith("xgb") else "fusion"
            for seed in SEEDS:
                z = np.load(scope / kind / model / f"seed_{seed}" / "predictions.npz")
                for split in ("val", "test"):
                    ids, labels = z[f"{split}_account_ids"], np.asarray(z[f"{split}_labels"]).astype(int)
                    m = meta.loc[ids]
                    if not np.array_equal(m["label"].to_numpy().astype(int), labels):
                        raise RuntimeError(f"{version} {model} {seed} {split}: labels disagree with typology.parquet")
                    groups = np.where(labels == 1, m["typology"].fillna("").map(typology_group).to_numpy(), "")
                    scores = np.asarray(z[f"{split}_scores"], dtype=np.float64)
                    for group in ("behavioural_change", "structure"):
                        rows.append({"version": version, "model": model, "seed": seed, "split": split,
                                     "group": group, "positives": int((groups == group).sum()),
                                     "ap": group_ap(scores, labels, groups, group)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = run(args.results, args.inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "group_ap_per_seed.csv", index=False)
    table = frame.pivot_table(index=["split", "group", "version"], columns="model", values="ap", aggfunc="mean")
    table = table[list(MODELS)]
    table.to_csv(args.out / "group_ap_summary.csv")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string())
    print(frame.groupby(["split", "group"]).positives.first().to_string())


if __name__ == "__main__":
    main()
