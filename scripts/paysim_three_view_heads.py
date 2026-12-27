r"""
paysim_three_view_heads.py
--------------------------
PaySim three-view ablations (protocol: docs/PAYSIM_THREE_VIEW_ABLATIONS.md, written before any head
was trained). Exploratory: PaySim's test split and the G view's test scores were read earlier.

For every non-empty subset of {S, T, G} and seeds 42/123/456/256/789, trains a fusion head on frozen
128-d embeddings with the B4E procedure, imported unchanged (src/eth_phish/fusion.py: `assemble`,
which checks row alignment and standardises with train statistics, and `train_head` with `HEAD`).
  S  results/verification/colab_2026-09-14/fusion_complete/results/fusion/embeddings/semantic/seed_*  (September run)
  T  results/verification/colab_2026-09-14/fusion_complete/results/fusion/embeddings/temporal/seed_*  (September run)
  G  results/fusion/embeddings/structural_balances/seed_*   (GATv2 with balance edge features)
Then writes per_seed.csv, summary.csv and contrasts.csv (C1-C6 and descriptive extras).

Commands:
    heads      train the 35 heads (completed ones are skipped)
    analyze    tables and paired contrasts; C5 needs results/baselines/xgboost/results_summary.json
               with all five seeds (the September run)

Usage:
    .\.venv310\Scripts\python.exe scripts/paysim_three_view_heads.py heads
    .\.venv310\Scripts\python.exe scripts/paysim_three_view_heads.py analyze
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eth_phish import metrics as M  # noqa: E402
from src.eth_phish.fusion import HEAD, assemble, train_head  # noqa: E402
from src.provenance import atomic_json, atomic_npz, json_hash, sha256  # noqa: E402

EMB = ROOT / "results" / "fusion" / "embeddings"
# The September five-seed S and T exports and XGBoost results live in the verified Colab cache
# (docs/PROJECT_STATE_2026-09-18.md); they were never pushed to HF. G is the new export.
SEPT = ROOT / "results" / "verification" / "colab_2026-09-14" / "fusion_complete" / "results"
OUT = ROOT / "results" / "fusion" / "three_view_v1"
VIEWS = {"S": "semantic", "T": "temporal", "G": "structural_balances"}
VIEW_ROOT = {"S": SEPT / "fusion" / "embeddings", "T": SEPT / "fusion" / "embeddings", "G": EMB}
XGBOOST_SUMMARY = SEPT / "baselines" / "xgboost" / "results_summary.json"
SUBSETS = tuple("".join(c) for n in (1, 2, 3) for c in itertools.combinations("STG", n))
SEEDS = (42, 123, 456, 256, 789)
SPLITS = ("train", "val", "test")
CONTRASTS = {"C1": ("ST", "T"), "C2": ("STG", "TG"), "C3": ("TG", "T"), "C4": ("STG", "ST"),
             "C5": ("STG", "xgboost"), "C6": ("S", "T")}
EXTRAS = {"SG-G": ("SG", "G"), "TG-G": ("TG", "G"), "STG-G": ("STG", "G")}


def load_view(letter, seed):
    out = {}
    for split in SPLITS:
        d = np.load(VIEW_ROOT[letter] / VIEWS[letter] / f"seed_{seed}" / f"{split}.npz", allow_pickle=False)
        out[split] = (d["account_ids"], d["embeddings"].astype(np.float32), d["labels"].astype(np.int8))
    return out


def heads():
    for seed in SEEDS:
        views = {letter: load_view(letter, seed) for letter in VIEWS}
        for subset in SUBSETS:
            out_dir = OUT / "heads" / subset / f"seed_{seed}"
            if (out_dir / "metrics.json").exists():
                print(f"head {subset} seed {seed}: done")
                continue
            data = assemble([views[letter] for letter in subset])
            best, history = train_head(data, seed, cfg=HEAD, device=torch.device("cpu"))
            out_dir.mkdir(parents=True, exist_ok=True)
            atomic_npz(out_dir / "predictions.npz",
                       **{f"{s}_scores": best[s].astype(np.float32) for s in ("val", "test")},
                       **{f"{s}_account_ids": data[s][0] for s in ("val", "test")},
                       **{f"{s}_labels": data[s][2] for s in ("val", "test")})
            atomic_json(out_dir / "metrics.json", {
                "subset": subset, "seed": seed, "head_config": HEAD, "head_config_hash": json_hash(HEAD),
                "val": M.alert_metrics(data["val"][2], best["val"]),
                "test": M.alert_metrics(data["test"][2], best["test"]),
                "selected": {"epoch": best["epoch"], "step": best["step"]}, "history": history,
                "embeddings_meta": {v: json.loads((VIEW_ROOT[v] / VIEWS[v] / f"seed_{seed}" / "meta.json").read_text())
                                    if (VIEW_ROOT[v] / VIEWS[v] / f"seed_{seed}" / "meta.json").exists() else None
                                    for v in subset}})
            print(f"head {subset} seed {seed}: val AP {best['ap']:.4f}", flush=True)


def xgboost_rows():
    path = XGBOOST_SUMMARY
    per_seed = json.loads(path.read_text()).get("per_seed", {})
    rows = []
    for seed in SEEDS:
        r = per_seed.get(f"xgboost_seed{seed}")
        if r is None:
            return [], f"xgboost seed {seed} missing from {path.relative_to(ROOT)}"
        rows += [{"model": "xgboost", "seed": seed, "split": "test", "ap": r["test_pr_auc"]},
                 {"model": "xgboost", "seed": seed, "split": "val", "ap": r["val_pr_auc"]}]
    return rows, None


def analyze():
    rows = []
    for subset in SUBSETS:
        for seed in SEEDS:
            m = json.loads((OUT / "heads" / subset / f"seed_{seed}" / "metrics.json").read_text())
            rows += [{"model": subset, "seed": seed, "split": s, **m[s]} for s in ("val", "test")]
    xgb, note = xgboost_rows()
    frame = pd.DataFrame(rows + xgb)
    frame.to_csv(OUT / "per_seed.csv", index=False)
    summary = frame.groupby(["model", "split"]).agg(["mean", "std"]).drop(columns="seed", level=0)
    summary.to_csv(OUT / "summary.csv")
    out = []
    for split in ("test", "val"):
        pivot = frame[frame.split == split].pivot(index="seed", columns="model", values="ap").loc[list(SEEDS)]
        for cid, (left, right) in {**CONTRASTS, **EXTRAS}.items():
            if left not in pivot or right not in pivot:
                out.append({"id": cid, "split": split, "contrast": f"{left} - {right}", "verdict": note})
                continue
            out.append({"id": cid, "split": split, "contrast": f"{left} - {right}",
                        "registered": cid in CONTRASTS, **M.paired((pivot[left] - pivot[right]).to_numpy())})
    contrasts = pd.DataFrame(out)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    test = frame[frame.split == "test"].groupby("model")["ap"].agg(["mean", "std"])
    print(test.round(4).to_string())
    print(contrasts[contrasts.split == "test"].round(4).to_string(index=False))
    atomic_json(OUT / "analysis.json", {"files": {p.name: sha256(p) for p in
                                                  (OUT / "per_seed.csv", OUT / "summary.csv", OUT / "contrasts.csv")},
                                        "xgboost_note": note})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["heads", "analyze"])
    {"heads": heads, "analyze": analyze}[parser.parse_args().command]()
