"""
train_fusion_v3.py
------------------
N-view late fusion — the v2 trainer generalised from the hardcoded
(semantic, temporal) pair to an arbitrary ordered list of views, for the
three-way Sem+Temp+Struct fusion of Track B. Optimisation and selection
machinery (step-resolution validation, warmup, smoothed checkpoint selection)
is ported from v2 unchanged; `FusionConfig` and the named configs are imported
from v2, not redefined.

Two-view equivalence contract
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
With views = (semantic, temporal) this module must reproduce a v2 run
*bit-for-bit* (same machine, same seed, same config). That holds because:

  * `ConcatFusionN` / `WeightedSumFusionN` instantiate parameters with the
    same shapes in the same order as the v1 classes, so identical torch RNG
    draws give identical initial weights;
  * "gated" with exactly two views maps to the original `GatedFusion` class —
    the sigmoid two-view gate has no unique N-view generalisation, so the
    two-view architecture is kept verbatim and `GatedFusionN` (softmax over
    views, per-dimension) is *defined* as the three-way gated architecture;
  * the training loop consumes RNG in the same sequence as v2
    (seed -> model init -> one permutation per epoch).

`scripts/verify_v3_matches_v2.py` checks this on the real PaySim embeddings;
`tests/test_fusion_v3.py` checks it on synthetic data in CI.

Outputs (existing PaySim trees are refused, per the preservation rule):
    results/fusion/<experiment>/<config>/<strategy>/seed_<seed>/results.json
    results/fusion/<experiment>/<config>/<strategy>/seed_<seed>/fusion_model.pt

Usage:
    python -m src.fusion.train_fusion_v3 --views semantic temporal structural \
        --experiment trie_ibm_aml --config stable --seeds 42 123 456 256 789
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.train_fusion import (
    EMBEDDINGS_ROOT,
    GatedFusion,
    ViewScaler,
    _mlp_head,
)
from src.fusion.train_fusion_v2 import (
    CONFIGS,
    EvalPoint,
    FusionConfig,
    _lr_at,
    resolve_embeddings_root,
)
from src.semantic_encoder.training.evaluate import compute_metrics, find_optimal_threshold

FUSION_ROOT = PROJECT_ROOT / "results" / "fusion"

# Completed PaySim experiment trees — never write into these.
PROTECTED_EXPERIMENTS = ("pairwise", "pairwise_v2", "pairwise_v2_tuned", "fusion_search")

DEFAULT_VIEWS = ("semantic", "temporal")
SPLITS = ("train", "val", "test")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Data loading ─────────────────────────────────────────────────────────────

def load_views_n(
    seed: int,
    views: Sequence[str] = DEFAULT_VIEWS,
    root: Path | None = None,
) -> Dict[str, Dict]:
    """Load an ordered list of views for one seed.

    Returns data[split] with keys 'X' (list of float32 arrays, one per view,
    in `views` order), 'y', 'account_ids'. Row alignment and label agreement
    are asserted against the first view.
    """
    if len(views) < 2:
        raise ValueError(f"Fusion needs at least two views, got {list(views)}")
    root = EMBEDDINGS_ROOT if root is None else Path(root)
    data: Dict[str, Dict] = {}
    for split in SPLITS:
        loaded = {}
        for view in views:
            path = root / view / f"seed_{seed}" / f"{split}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {path} — run export_embeddings for '{view}' seed {seed} first.")
            loaded[view] = np.load(path, allow_pickle=False)

        first = loaded[views[0]]
        for view in views[1:]:
            if not np.array_equal(first["account_ids"], loaded[view]["account_ids"]):
                raise RuntimeError(
                    f"Row misalignment between '{views[0]}' and '{view}' in split "
                    f"'{split}' seed {seed} — re-run check_alignment and re-export.")
            if not np.array_equal(first["labels"], loaded[view]["labels"]):
                raise RuntimeError(
                    f"Label mismatch between '{views[0]}' and '{view}' in split "
                    f"'{split}' seed {seed}.")

        data[split] = {
            "X": [loaded[v]["embeddings"].astype(np.float32) for v in views],
            "y": first["labels"].astype(np.float32),
            "account_ids": first["account_ids"],
        }
    return data


# ── N-view fusion models ─────────────────────────────────────────────────────

class ConcatFusionN(nn.Module):
    """[h_1 ; ... ; h_N] -> MLP. For N=2, parameter-identical to v1 ConcatFusion."""

    def __init__(self, dim: int, n_views: int, hidden_dims, dropout: float):
        super().__init__()
        self.head = _mlp_head(dim * n_views, hidden_dims, dropout)

    def forward(self, *views: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat(list(views), dim=1)).squeeze(-1)


class WeightedSumFusionN(nn.Module):
    """softmax(w) . stack(proj_i(h_i)) -> MLP. For N=2, parameter-identical to
    v1 WeightedSumFusion (projections created in view order, then the logits
    parameter, then the head — the same construction sequence)."""

    def __init__(self, dim: int, n_views: int, hidden_dims, dropout: float):
        super().__init__()
        self.projs = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_views))
        self.view_logits = nn.Parameter(torch.zeros(n_views))
        self.head = _mlp_head(dim, hidden_dims, dropout)

    def forward(self, *views: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.view_logits, dim=0)
        fused = sum(w[i] * self.projs[i](h) for i, h in enumerate(views))
        return self.head(fused).squeeze(-1)


class GatedFusionN(nn.Module):
    """Per-dimension softmax gate over N projected views -> MLP.

    This is the *three-way definition* of gated fusion: the two-view sigmoid
    gate (g, 1-g) has no unique N-view generalisation, so N=2 keeps the
    original GatedFusion class and this module requires N >= 3.
    """

    def __init__(self, dim: int, n_views: int, hidden_dims, dropout: float):
        super().__init__()
        if n_views < 3:
            raise ValueError(
                "GatedFusionN defines the N>=3 architecture; two views use "
                "the original GatedFusion class for exact v1/v2 equivalence.")
        self.n_views = n_views
        self.dim = dim
        self.projs = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_views))
        self.gate = nn.Linear(dim * n_views, dim * n_views)
        self.head = _mlp_head(dim, hidden_dims, dropout)

    def forward(self, *views: torch.Tensor) -> torch.Tensor:
        stacked = torch.cat(list(views), dim=1)
        gates = self.gate(stacked).view(-1, self.n_views, self.dim)
        gates = torch.softmax(gates, dim=1)
        projected = torch.stack([p(h) for p, h in zip(self.projs, views)], dim=1)
        fused = (gates * projected).sum(dim=1)
        return self.head(fused).squeeze(-1)


class _GatedFusionPair(GatedFusion):
    """v1 GatedFusion with the v3 constructor/forward signature."""

    def __init__(self, dim: int, n_views: int, hidden_dims, dropout: float):
        assert n_views == 2
        super().__init__(dim, hidden_dims, dropout)

    def forward(self, *views: torch.Tensor) -> torch.Tensor:
        return super().forward(*views)


def build_model(strategy: str, dim: int, n_views: int, hidden_dims,
                dropout: float) -> nn.Module:
    if strategy == "concat":
        return ConcatFusionN(dim, n_views, hidden_dims, dropout)
    if strategy == "weighted":
        return WeightedSumFusionN(dim, n_views, hidden_dims, dropout)
    if strategy == "gated":
        if n_views == 2:
            return _GatedFusionPair(dim, n_views, hidden_dims, dropout)
        return GatedFusionN(dim, n_views, hidden_dims, dropout)
    raise KeyError(f"Unknown strategy '{strategy}'")


STRATEGY_NAMES = ("concat", "gated", "weighted")


# ── Training ─────────────────────────────────────────────────────────────────

def _predict(model: nn.Module, X: List[np.ndarray], device: torch.device,
             batch_size: int = 4096) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X[0]), batch_size):
            batch = [torch.from_numpy(x[i:i + batch_size]).to(device) for x in X]
            probs.append(torch.sigmoid(model(*batch)).cpu().numpy())
    return np.concatenate(probs)


def train_one(
    strategy: str,
    seed: int,
    data: Dict,
    cfg: FusionConfig,
    device: torch.device,
    out_dir: Path,
    views: Sequence[str] = DEFAULT_VIEWS,
    overwrite: bool = False,
) -> Dict:
    """Port of v2's train_one over a list of views. RNG consumption order is
    identical to v2 (seed -> scalers (no RNG) -> model init -> one permutation
    per epoch), which is what makes the two-view path bit-for-bit equivalent."""
    results_file = out_dir / "results.json"
    if results_file.exists() and not overwrite:
        metrics = json.loads(results_file.read_text())
        logger.info("SKIP %s/%s seed %d (results.json exists) test_pr_auc=%.4f",
                    cfg.name, strategy, seed, metrics.get("test_pr_auc", float("nan")))
        return metrics
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    scalers = [ViewScaler(data["train"]["X"][i]) for i in range(len(views))]
    X = {s: [scalers[i](d["X"][i]) for i in range(len(views))]
         for s, d in data.items()}
    y = {s: d["y"] for s, d in data.items()}

    dim = X["train"][0].shape[1]
    model = build_model(strategy, dim, len(views), list(cfg.hidden_dims),
                        cfg.dropout).to(device)

    n = len(y["train"])
    n_pos = int(y["train"].sum())
    pos_weight = cfg.pos_weight(n - n_pos, n_pos)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)

    steps_per_epoch = int(np.ceil(n / cfg.batch_size))
    eval_interval = max(1, steps_per_epoch // max(1, cfg.evals_per_epoch))
    logger.info("[%s/%s seed %d] views=%s pos_weight=%.1f dim=%d steps/epoch=%d "
                "eval every %d steps", cfg.name, strategy, seed, list(views),
                pos_weight, dim, steps_per_epoch, eval_interval)

    X_tr = X["train"]
    window: deque = deque(maxlen=cfg.smooth_window)
    curve: List[EvalPoint] = []
    best_smoothed, best_state, best_point, no_improve = -1.0, None, None, 0
    global_step, stop = 0, False
    started = time.time()

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            global_step += 1
            for group in optimizer.param_groups:
                group["lr"] = _lr_at(global_step, cfg)

            batch = [torch.from_numpy(x[idx]).to(device) for x in X_tr]
            yb = torch.from_numpy(y["train"][idx]).to(device)
            optimizer.zero_grad()
            loss = criterion(model(*batch), yb)
            loss.backward()
            optimizer.step()

            if global_step % eval_interval:
                continue

            val_ap = float(average_precision_score(
                y["val"], _predict(model, X["val"], device)))
            window.append(val_ap)
            point = EvalPoint(global_step, global_step / steps_per_epoch,
                              val_ap, float(np.mean(window)))
            curve.append(point)
            model.train()

            if point.smoothed > best_smoothed:
                best_smoothed, best_point, no_improve = point.smoothed, point, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= cfg.patience_evals:
                    logger.info("[%s/%s seed %d] early stop at step %d (epoch %.2f)",
                                cfg.name, strategy, seed, global_step, point.epoch)
                    stop = True
                    break
        if stop:
            break

    if best_state is None:
        raise RuntimeError(
            f"No evaluation ran for {cfg.name}/{strategy}/seed {seed}: "
            f"{steps_per_epoch} steps/epoch, eval_interval {eval_interval}.")
    model.load_state_dict(best_state)

    val_probs = _predict(model, X["val"], device)
    threshold = find_optimal_threshold(y["val"].astype(int), val_probs)
    val_metrics = {f"val_{k}": v for k, v in
                   compute_metrics(y["val"].astype(int), val_probs, threshold).items()}
    test_probs = _predict(model, X["test"], device)
    test_metrics = {f"test_{k}": v for k, v in
                    compute_metrics(y["test"].astype(int), test_probs, threshold).items()}

    metrics = {
        **val_metrics, **test_metrics,
        "strategy": strategy,
        "seed": seed,
        "views": list(views),
        "config_name": cfg.name,
        "config_fingerprint": cfg.fingerprint(),
        "config": asdict(cfg),
        "best_step": best_point.step,
        "best_epoch": best_point.epoch,
        "best_val_pr_auc": best_point.val_ap,
        "best_smoothed_val_pr_auc": best_smoothed,
        "n_evals": len(curve),
        "steps_per_epoch": steps_per_epoch,
        "eval_interval": eval_interval,
        "selected_fraction": best_point.step / max(curve[-1].step, 1),
        "pos_weight": pos_weight,
        "train_seconds": round(time.time() - started, 1),
        "val_curve": [asdict(p) for p in curve],
    }

    torch.save({"state_dict": model.state_dict(),
                "strategy": strategy,
                "views": list(views),
                "config": asdict(cfg),
                "scalers": {view: {"mean": sc.mean, "std": sc.std}
                            for view, sc in zip(views, scalers)}},
               out_dir / "fusion_model.pt")
    results_file.write_text(json.dumps(metrics, indent=2))
    logger.info("[%s/%s seed %d] DONE val_pr=%.4f test_pr=%.4f epoch=%.2f (%.0fs) → %s",
                cfg.name, strategy, seed, metrics["val_pr_auc"], metrics["test_pr_auc"],
                best_point.epoch, metrics["train_seconds"], out_dir)
    return metrics


# ── Orchestration ────────────────────────────────────────────────────────────

def run(
    config: FusionConfig,
    seeds,
    strategies,
    views: Sequence[str],
    experiment: str,
    embeddings_root: Optional[Path] = None,
    overwrite: bool = False,
) -> List[Dict]:
    if experiment in PROTECTED_EXPERIMENTS:
        raise ValueError(
            f"'{experiment}' holds completed PaySim results — choose a new "
            f"--experiment name (protected: {PROTECTED_EXPERIMENTS}).")
    embeddings_root = resolve_embeddings_root(embeddings_root)
    logger.info("Embeddings root: %s",
                embeddings_root or "results/fusion/embeddings (in-repo default)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = FUSION_ROOT / experiment / config.name
    collected = []
    for seed in seeds:
        data = load_views_n(seed, views=views, root=embeddings_root)
        for strategy in strategies:
            collected.append(train_one(
                strategy, seed, data, config, device,
                out_root / strategy / f"seed_{seed}",
                views=views, overwrite=overwrite))
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", default=list(DEFAULT_VIEWS),
                        help="Ordered view names; each must have exported "
                             "embeddings under <root>/<view>/seed_*/")
    parser.add_argument("--config", default="stable", choices=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGY_NAMES),
                        choices=list(STRATEGY_NAMES))
    parser.add_argument("--experiment", required=True,
                        help="Output group under results/fusion/. Completed "
                             "PaySim trees are refused.")
    parser.add_argument("--embeddings-root", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run(CONFIGS[args.config], args.seeds, args.strategies, views=args.views,
        experiment=args.experiment, embeddings_root=args.embeddings_root,
        overwrite=args.overwrite)


if __name__ == "__main__":
    main()
