"""
train_fusion.py
---------------
Train pairwise (and later three-way) late-fusion models over exported encoder
embeddings.

Inputs are the npz files produced by `export_embeddings.py` — per-view 128-d
embeddings in a canonical account_id-sorted order, so views align row-wise by
construction (asserted again at load time anyway).

Fusion strategies (all end in the same MLP head as the standalone encoders —
hidden (256, 128), dropout 0.3 — for a fair comparison):
  concat   : [h_sem ; h_tem]                       -> MLP        (256-d in)
  weighted : softmax(w)·stack(h_sem_p, h_tem_p)    -> MLP        (128-d in)
             (each view first passes a Linear 128->128; w is 2 learned scalars)
  gated    : g = sigmoid(W_g [h_sem ; h_tem]); g⊙h_sem_p + (1-g)⊙h_tem_p -> MLP
             (per-dimension gate; the model chooses per-account which view to trust)

Each view is standardized per-dimension with statistics fitted on the training
split only (the two encoders emit embeddings on very different scales).

Protocol (identical to the standalone encoders): weighted BCE with
pos_weight = n_neg/n_pos, Adam lr 1e-3, batch 128 (from experiment_config),
early stopping on val PR-AUC (patience 5), threshold chosen on the val PR
curve, PR-AUC primary.

Outputs:
    results/fusion/pairwise/{strategy}/seed_{seed}/results.json
    results/fusion/pairwise/{strategy}/seed_{seed}/fusion_model.pt
    results/fusion/pairwise/results_summary.json  (regenerated over all runs)

Usage:
    python -m src.fusion.train_fusion --strategies concat gated weighted --seeds 123 456
    python -m src.fusion.train_fusion --strategies concat --seeds 123
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic_encoder.utils.config import CFG
from src.semantic_encoder.training.evaluate import (
    compute_metrics,
    find_optimal_threshold,
)

EMBEDDINGS_ROOT = PROJECT_ROOT / "results" / "fusion" / "embeddings"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "fusion" / "pairwise"

SPLITS = ("train", "val", "test")
VIEWS = ("semantic", "temporal")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Data loading ─────────────────────────────────────────────────────────────

def load_views(seed: int, root: Path | None = None) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Load both views for one seed. Returns data[split] with keys
    'X_sem', 'X_tem', 'y', 'account_ids' — row-aligned and verified.

    `root` defaults to the in-repo export directory; pass a verified snapshot
    folder (see scripts/fetch_fusion_embeddings.py) to train off downloaded
    embeddings without copying them into results/.
    """
    root = EMBEDDINGS_ROOT if root is None else Path(root)
    data: Dict[str, Dict[str, np.ndarray]] = {}
    for split in SPLITS:
        views = {}
        for view in VIEWS:
            path = root / view / f"seed_{seed}" / f"{split}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {path} — run export_embeddings for '{view}' seed {seed} first."
                )
            views[view] = np.load(path, allow_pickle=False)

        sem, tem = views["semantic"], views["temporal"]
        if not np.array_equal(sem["account_ids"], tem["account_ids"]):
            raise RuntimeError(
                f"Row misalignment between views in split '{split}' seed {seed} — "
                "re-run check_alignment and re-export."
            )
        if not np.array_equal(sem["labels"], tem["labels"]):
            raise RuntimeError(f"Label mismatch between views in split '{split}' seed {seed}.")

        data[split] = {
            "X_sem": sem["embeddings"].astype(np.float32),
            "X_tem": tem["embeddings"].astype(np.float32),
            "y": sem["labels"].astype(np.float32),
            "account_ids": sem["account_ids"],
        }
    return data


class ViewScaler:
    """Per-dimension standardization fitted on the training split only."""

    def __init__(self, X_train: np.ndarray):
        if not np.isfinite(X_train).all():
            raise ValueError('Nonfinite training embeddings')
        self.mean = X_train.mean(axis=0, dtype=np.float64)
        raw_std = X_train.std(axis=0, dtype=np.float64)
        self.threshold = 1e-8  # fixed before evaluation; fitted statistics use train only
        self.constant = raw_std <= self.threshold
        self.std = np.where(self.constant, 1.0, raw_std)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        scaled = ((X - self.mean) / self.std).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError('Nonfinite scaled embeddings')
        return scaled


# ── Fusion models ────────────────────────────────────────────────────────────

def _mlp_head(input_dim: int, hidden_dims, dropout: float) -> nn.Sequential:
    layers, dims = [], [input_dim] + list(hidden_dims)
    for i in range(len(dims) - 1):
        layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU(), nn.Dropout(dropout)]
    layers.append(nn.Linear(dims[-1], 1))
    return nn.Sequential(*layers)


class ConcatFusion(nn.Module):
    def __init__(self, dim: int, hidden_dims, dropout: float):
        super().__init__()
        self.head = _mlp_head(dim * 2, hidden_dims, dropout)

    def forward(self, h_sem, h_tem):
        return self.head(torch.cat([h_sem, h_tem], dim=1)).squeeze(-1)


class WeightedSumFusion(nn.Module):
    def __init__(self, dim: int, hidden_dims, dropout: float):
        super().__init__()
        self.proj_sem = nn.Linear(dim, dim)
        self.proj_tem = nn.Linear(dim, dim)
        self.view_logits = nn.Parameter(torch.zeros(2))
        self.head = _mlp_head(dim, hidden_dims, dropout)

    def forward(self, h_sem, h_tem):
        w = torch.softmax(self.view_logits, dim=0)
        fused = w[0] * self.proj_sem(h_sem) + w[1] * self.proj_tem(h_tem)
        return self.head(fused).squeeze(-1)


class GatedFusion(nn.Module):
    def __init__(self, dim: int, hidden_dims, dropout: float):
        super().__init__()
        self.proj_sem = nn.Linear(dim, dim)
        self.proj_tem = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim * 2, dim)
        self.head = _mlp_head(dim, hidden_dims, dropout)

    def forward(self, h_sem, h_tem):
        g = torch.sigmoid(self.gate(torch.cat([h_sem, h_tem], dim=1)))
        fused = g * self.proj_sem(h_sem) + (1.0 - g) * self.proj_tem(h_tem)
        return self.head(fused).squeeze(-1)


STRATEGIES = {
    "concat": ConcatFusion,
    "weighted": WeightedSumFusion,
    "gated": GatedFusion,
}


# ── Training loop ────────────────────────────────────────────────────────────

def _predict(model, X_sem, X_tem, device, batch_size=4096) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_sem), batch_size):
            hs = torch.from_numpy(X_sem[i:i + batch_size]).to(device)
            ht = torch.from_numpy(X_tem[i:i + batch_size]).to(device)
            probs.append(torch.sigmoid(model(hs, ht)).cpu().numpy())
    return np.concatenate(probs)


def train_one(strategy: str, seed: int, data, device: torch.device) -> Dict:
    out_dir = OUTPUT_ROOT / strategy / f"seed_{seed}"
    results_file = out_dir / "results.json"
    if results_file.exists():
        metrics = json.loads(results_file.read_text())
        logger.info("SKIP %s seed %d (results.json exists) test_pr_auc=%.4f",
                    strategy, seed, metrics.get("test_pr_auc", float("nan")))
        return metrics
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Standardize each view on train statistics
    scal_sem = ViewScaler(data["train"]["X_sem"])
    scal_tem = ViewScaler(data["train"]["X_tem"])
    X = {s: (scal_sem(d["X_sem"]), scal_tem(d["X_tem"])) for s, d in data.items()}
    y = {s: d["y"] for s, d in data.items()}

    mc = CFG.get("models", {})
    hidden_dims = mc.get("downstream_mlp", {}).get("hidden_dims", [256, 128])
    dropout = mc.get("downstream_mlp", {}).get("dropout", 0.3)
    tc = mc.get("training", {})
    batch_size = tc.get("batch_size", 128)
    max_epochs = tc.get("max_epochs_mlp", 50)
    patience = tc.get("early_stopping_patience", 5)
    lr = tc.get("lr_mlp", 1e-3)

    dim = X["train"][0].shape[1]
    model = STRATEGIES[strategy](dim, hidden_dims, dropout).to(device)

    n_pos = int(y["train"].sum())
    n_neg = len(y["train"]) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    logger.info("[%s seed %d] pos_weight=%.1f  dim=%d  device=%s",
                strategy, seed, pos_weight.item(), dim, device)

    from sklearn.metrics import average_precision_score

    Xs_tr, Xt_tr = X["train"]
    n = len(y["train"])
    best_val, best_state, best_epoch, no_improve = -1.0, None, 0, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            hs = torch.from_numpy(Xs_tr[idx]).to(device)
            ht = torch.from_numpy(Xt_tr[idx]).to(device)
            yb = torch.from_numpy(y["train"][idx]).to(device)
            optimizer.zero_grad()
            loss = criterion(model(hs, ht), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        val_probs = _predict(model, *X["val"], device)
        val_pr = average_precision_score(y["val"], val_probs)
        logger.info("[%s seed %d] epoch %d/%d loss=%.4f val_pr_auc=%.4f",
                    strategy, seed, epoch, max_epochs, total_loss / n, val_pr)

        if val_pr > best_val:
            best_val, best_epoch, no_improve = val_pr, epoch, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("[%s seed %d] early stop at epoch %d", strategy, seed, epoch)
                break

    model.load_state_dict(best_state)

    val_probs = _predict(model, *X["val"], device)
    threshold = find_optimal_threshold(y["val"].astype(int), val_probs)
    val_metrics = {f"val_{k}": v for k, v in
                   compute_metrics(y["val"].astype(int), val_probs, threshold).items()}
    test_probs = _predict(model, *X["test"], device)
    test_metrics = {f"test_{k}": v for k, v in
                    compute_metrics(y["test"].astype(int), test_probs, threshold).items()}

    metrics = {**val_metrics, **test_metrics,
               "best_epoch": best_epoch, "best_val_pr_auc": best_val,
               "strategy": strategy, "seed": seed}

    torch.save({"state_dict": model.state_dict(),
                "strategy": strategy,
                "scaler_sem": {"mean": scal_sem.mean, "std": scal_sem.std,
                               "constant": scal_sem.constant, "threshold": scal_sem.threshold},
                "scaler_tem": {"mean": scal_tem.mean, "std": scal_tem.std,
                               "constant": scal_tem.constant, "threshold": scal_tem.threshold}},
               out_dir / "fusion_model.pt")
    results_file.write_text(json.dumps(metrics, indent=2))
    logger.info("[%s seed %d] DONE val_pr=%.4f test_pr=%.4f → %s",
                strategy, seed, metrics["val_pr_auc"], metrics["test_pr_auc"], out_dir)
    return metrics


def write_summary() -> None:
    """Aggregate every completed run into results_summary.json."""
    summary: Dict[str, Dict] = {}
    for strategy_dir in sorted(OUTPUT_ROOT.glob("*/")):
        strategy = strategy_dir.name
        per_seed = {}
        for rf in sorted(strategy_dir.glob("seed_*/results.json")):
            per_seed[rf.parent.name] = json.loads(rf.read_text())
        if not per_seed:
            continue
        tests = [m["test_pr_auc"] for m in per_seed.values()]
        vals = [m["val_pr_auc"] for m in per_seed.values()]
        summary[strategy] = {
            "test_pr_auc_mean": float(np.mean(tests)),
            "test_pr_auc_std": float(np.std(tests)),
            "val_pr_auc_mean": float(np.mean(vals)),
            "n_seeds": len(per_seed),
            "per_seed": per_seed,
        }
    (OUTPUT_ROOT / "results_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Summary → %s", OUTPUT_ROOT / "results_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategies", nargs="+", default=["concat", "gated", "weighted"],
                        choices=list(STRATEGIES))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        data = load_views(seed)
        for strategy in args.strategies:
            train_one(strategy, seed, data, device)
    write_summary()


if __name__ == "__main__":
    main()
