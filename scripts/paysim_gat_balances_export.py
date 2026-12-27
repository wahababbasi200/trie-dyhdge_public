r"""
paysim_gat_balances_export.py
-----------------------------
Exports the 128-d embeddings and probabilities of the balance-feature GATv2 on PaySim
(scripts/paysim_gat_balances.py, 5 seeds) in the fusion format, as the PaySim G view:
    results/fusion/embeddings/structural_balances/seed_<seed>/{train,val,test}.npz
        account_ids (sorted), embeddings (n,128) float32, probs float32, labels int8
    results/fusion/embeddings/structural_balances/seed_<seed>/meta.json

Mirrors src/fusion/export_embeddings.export_structural: the same time-bounded snapshots the
model trained on (each split's own), exhaustive neighbourhoods (EVAL_FANOUT), rows in canonical
account order. Refuses to finish unless the exported test probabilities reproduce the run's
recorded test AP within 1e-6. Existing seeds are skipped.

Usage:
    .\.venv310\Scripts\python.exe scripts/paysim_gat_balances_export.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json, atomic_npz, sha256  # noqa: E402
from src.structural_encoder.data.loaders import EVAL_FANOUT, predict_in_batches  # noqa: E402
from src.structural_encoder.models.gat_model import load_model  # noqa: E402

SEEDS = (42, 123, 456, 256, 789)
CACHE = ROOT / "data" / "processed" / "structural" / "paysim_balances" / "snapshots.pt"
ARTIFACTS = ROOT / "results" / "structural_encoder" / "model_artifacts" / "paysim_balances"
OUT = ROOT / "results" / "fusion" / "embeddings" / "structural_balances"


def main():
    device = torch.device("cpu")
    # Our own pickled GraphSnapshot dataclasses, as train.py loads its cache.
    snaps = torch.load(CACHE, map_location="cpu", weights_only=False)
    for seed in SEEDS:
        out_dir = OUT / f"seed_{seed}"
        if (out_dir / "meta.json").exists():
            print(f"seed {seed}: already exported")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = ARTIFACTS / f"seed_{seed}" / "gat_classifier.pt"
        recorded = json.loads((ARTIFACTS / f"seed_{seed}" / "results.json").read_text())
        model = load_model(str(ckpt)).to(device).eval()
        meta = {"encoder": "gat_balances", "seed": seed, "dataset": "paysim", "eval_fanout": EVAL_FANOUT,
                "checkpoint_sha256": sha256(ckpt), "snapshots_sha256": sha256(CACHE),
                "test_pr_auc_recorded": recorded["test_pr_auc"]}
        for split in ("train", "val", "test"):
            snap = snaps[split]
            probs, emb = predict_in_batches(model, snap, device, fanout=EVAL_FANOUT, return_embeddings=True)
            ids = np.asarray(snap.labeled_account_ids)
            order = np.argsort(ids)
            labels = snap.y.numpy().astype(np.int8)
            atomic_npz(out_dir / f"{split}.npz", account_ids=ids[order], embeddings=emb[order].astype(np.float32),
                       probs=probs[order].astype(np.float32), labels=labels[order])
            meta[f"{split}_pr_auc_exported"] = float(average_precision_score(labels, probs))
            print(f"seed {seed} {split}: {len(ids):,} accounts, AP {meta[f'{split}_pr_auc_exported']:.4f}", flush=True)
        gap = abs(meta["test_pr_auc_exported"] - recorded["test_pr_auc"])
        if gap > 1e-6:
            raise RuntimeError(f"seed {seed}: exported test AP differs from the recorded run by {gap:.2e}")
        atomic_json(out_dir / "meta.json", meta)


if __name__ == "__main__":
    main()
