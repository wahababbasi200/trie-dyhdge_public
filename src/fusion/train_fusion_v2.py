"""
train_fusion_v2.py
------------------
Fusion training with step-resolution validation, LR warmup and smoothed
checkpoint selection. Same models, same capacity, same data as
`train_fusion.py` — only the optimisation and model-selection machinery differ.

Why this exists
~~~~~~~~~~~~~~~
`docs/PAYSIM_FUSION_GAP_DIAGNOSIS_2026-09-17.md` measured three things over the
fifteen completed v1 runs:

  * seed explains 87.7% of test-AP variance, fusion strategy 0.6%;
  * validation AP spans 0.0107 while test AP spans 0.0346, r = +0.45;
  * three of fifteen runs select their checkpoint at epoch 1, and every run
    loses ROC-AUC from validation to test while both tree ensembles hold flat.

v1 evaluates validation once per epoch. At batch 128 over 356,695 training rows
that is one measurement every 2,787 optimiser steps, so a run whose optimum sits
inside the first epoch has no checkpoint anywhere near it — the "best_epoch = 1"
runs are that failure, not a claim that one epoch was enough. This module
measures validation several times per epoch, warms the learning rate up instead
of starting at 1e-3 with pos_weight 104, and selects on a smoothed validation
curve so a single noisy spike cannot capture the checkpoint.

What is deliberately NOT changed: hidden dims, dropout, the three fusion
architectures, the embeddings, the splits, the pos_weight formula, and the
val-threshold-applied-to-test protocol. Capacity is held fixed so that any
change is attributable to optimisation and selection.

Honesty constraints
~~~~~~~~~~~~~~~~~~~
Evaluating validation more often increases selection pressure on validation, so
validation AP from this module is NOT comparable to a v1 validation AP as a
measure of generalisation. Smoothed selection exists to damp that. The
step-A protocol runs exactly two pre-specified configurations (control and
stable) so there is no selection over configurations on test. Any search over
more configurations belongs in step B and must rank on mean validation AP across
all five seeds — see scripts/run_fusion_experiment.py.

Outputs (v1 results under results/fusion/pairwise/ are never touched):
    results/fusion/<experiment>/<config>/<strategy>/seed_<seed>/results.json
    results/fusion/<experiment>/<config>/<strategy>/seed_<seed>/fusion_model.pt

Usage:
    python -m src.fusion.train_fusion_v2 --config stable --seeds 42 123 456 256 789
    python -m src.fusion.train_fusion_v2 --config control --seeds 42 \
        --embeddings-root results/verification/fusion_train_embeddings/results/fusion/embeddings
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.train_fusion import STRATEGIES, ViewScaler, load_views, _predict
from src.semantic_encoder.training.evaluate import compute_metrics, find_optimal_threshold

FUSION_ROOT = PROJECT_ROOT / "results" / "fusion"

# Where scripts/fetch_fusion_embeddings.py puts the SHA-verified exports.
FETCHED_EMBEDDINGS = (PROJECT_ROOT / "results" / "verification" / "colab_2026-09-14" /
                      "fusion_complete" / "results" / "fusion" / "embeddings")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FusionConfig:
    """Every knob that can change a run, recorded verbatim in results.json."""

    name: str
    # capacity — held fixed across step A
    hidden_dims: tuple = (256, 128)
    dropout: float = 0.3
    # optimisation
    lr: float = 1e-3
    warmup_steps: int = 0
    weight_decay: float = 0.0
    batch_size: int = 128
    max_epochs: int = 50
    pos_weight_mode: str = "full"          # full | sqrt | none | <float as str>
    # validation cadence and checkpoint selection
    evals_per_epoch: int = 1
    smooth_window: int = 1                 # 1 reproduces v1's raw-argmax selection
    patience_evals: int = 5                # counted in evaluations, not epochs

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def pos_weight(self, n_neg: int, n_pos: int) -> float:
        ratio = n_neg / max(n_pos, 1)
        if self.pos_weight_mode == "full":
            return ratio
        if self.pos_weight_mode == "sqrt":
            return float(np.sqrt(ratio))
        if self.pos_weight_mode == "none":
            return 1.0
        return float(self.pos_weight_mode)


# CONTROL reproduces v1 exactly: one validation measurement per epoch, no warmup,
# raw-argmax selection, lr 1e-3. It is the baseline the stable config is read against.
CONTROL = FusionConfig(name="control")

# STABLE is the single pre-specified fix from the diagnosis. Capacity is identical
# to CONTROL; only the learning-rate schedule, validation cadence and checkpoint
# selection change. Chosen mechanistically, not by searching test scores.
STABLE = FusionConfig(
    name="stable",
    lr=3e-4,                # 1e-3 with pos_weight 104 overshoots within epoch 1
    warmup_steps=500,       # ~0.2 epochs of linear ramp out of the random init
    weight_decay=1e-5,      # mild; the head is small and the input is standardized
    evals_per_epoch=8,      # a measurement every ~350 steps instead of every 2,787
    smooth_window=3,        # select on a 3-eval mean, not a single spike
    patience_evals=12,      # ~1.5 epochs of no improvement, matched to the cadence
    max_epochs=30,
)

CONFIGS: Dict[str, FusionConfig] = {c.name: c for c in (CONTROL, STABLE)}


# ── Training ─────────────────────────────────────────────────────────────────

@dataclass
class EvalPoint:
    step: int
    epoch: float
    val_ap: float
    smoothed: float


def _lr_at(step: int, cfg: FusionConfig) -> float:
    """Linear warmup then constant. step is 1-based."""
    if cfg.warmup_steps <= 0:
        return cfg.lr
    return cfg.lr * min(1.0, step / cfg.warmup_steps)


def train_one(
    strategy: str,
    seed: int,
    data: Dict,
    cfg: FusionConfig,
    device: torch.device,
    out_dir: Path,
    overwrite: bool = False,
) -> Dict:
    results_file = out_dir / "results.json"
    if results_file.exists() and not overwrite:
        metrics = json.loads(results_file.read_text())
        logger.info("SKIP %s/%s seed %d (results.json exists) test_pr_auc=%.4f",
                    cfg.name, strategy, seed, metrics.get("test_pr_auc", float("nan")))
        return metrics
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    scal_sem = ViewScaler(data["train"]["X_sem"])
    scal_tem = ViewScaler(data["train"]["X_tem"])
    X = {s: (scal_sem(d["X_sem"]), scal_tem(d["X_tem"])) for s, d in data.items()}
    y = {s: d["y"] for s, d in data.items()}

    dim = X["train"][0].shape[1]
    model = STRATEGIES[strategy](dim, list(cfg.hidden_dims), cfg.dropout).to(device)

    n = len(y["train"])
    n_pos = int(y["train"].sum())
    pos_weight = cfg.pos_weight(n - n_pos, n_pos)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)

    steps_per_epoch = int(np.ceil(n / cfg.batch_size))
    # Floored, so when steps_per_epoch is not a multiple of evals_per_epoch the run
    # gets slightly MORE measurements than requested, never fewer.
    eval_interval = max(1, steps_per_epoch // max(1, cfg.evals_per_epoch))
    logger.info("[%s/%s seed %d] pos_weight=%.1f dim=%d steps/epoch=%d eval every %d steps",
                cfg.name, strategy, seed, pos_weight, dim, steps_per_epoch, eval_interval)

    Xs_tr, Xt_tr = X["train"]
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

            hs = torch.from_numpy(Xs_tr[idx]).to(device)
            ht = torch.from_numpy(Xt_tr[idx]).to(device)
            yb = torch.from_numpy(y["train"][idx]).to(device)
            optimizer.zero_grad()
            loss = criterion(model(hs, ht), yb)
            loss.backward()
            optimizer.step()

            if global_step % eval_interval:
                continue

            val_ap = float(average_precision_score(
                y["val"], _predict(model, *X["val"], device)))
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

    val_probs = _predict(model, *X["val"], device)
    threshold = find_optimal_threshold(y["val"].astype(int), val_probs)
    val_metrics = {f"val_{k}": v for k, v in
                   compute_metrics(y["val"].astype(int), val_probs, threshold).items()}
    test_probs = _predict(model, *X["test"], device)
    test_metrics = {f"test_{k}": v for k, v in
                    compute_metrics(y["test"].astype(int), test_probs, threshold).items()}

    # Selection-health diagnostics. `selected_fraction` near 0 is the v1 pathology:
    # the checkpoint sits at the very start of training with nothing measured before it.
    metrics = {
        **val_metrics, **test_metrics,
        "strategy": strategy,
        "seed": seed,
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
                "config": asdict(cfg),
                "scaler_sem": {"mean": scal_sem.mean, "std": scal_sem.std},
                "scaler_tem": {"mean": scal_tem.mean, "std": scal_tem.std}},
               out_dir / "fusion_model.pt")
    results_file.write_text(json.dumps(metrics, indent=2))
    logger.info("[%s/%s seed %d] DONE val_pr=%.4f test_pr=%.4f epoch=%.2f (%.0fs) → %s",
                cfg.name, strategy, seed, metrics["val_pr_auc"], metrics["test_pr_auc"],
                best_point.epoch, metrics["train_seconds"], out_dir)
    return metrics


def resolve_embeddings_root(explicit: Optional[Path] = None) -> Optional[Path]:
    """
    Pick the embeddings source, loudly.

    An explicit path wins and must exist — a typo or an unset shell variable
    should stop the run, not silently fall through to a different tree. With
    nothing given, prefer the verified snapshot cache if it is on disk, else
    return None so load_views() uses the in-repo export directory.
    """
    if explicit is not None:
        root = Path(explicit)
        if not root.is_dir():
            raise FileNotFoundError(
                f"--embeddings-root does not exist: {root}\n"
                f"Run scripts/fetch_fusion_embeddings.py, or omit the flag to use "
                f"{FETCHED_EMBEDDINGS} when present.")
        return root
    return FETCHED_EMBEDDINGS if FETCHED_EMBEDDINGS.is_dir() else None


def run(
    config: FusionConfig,
    seeds,
    strategies,
    experiment: str = "pairwise_v2",
    embeddings_root: Optional[Path] = None,
    overwrite: bool = False,
) -> List[Dict]:
    embeddings_root = resolve_embeddings_root(embeddings_root)
    logger.info("Embeddings root: %s",
                embeddings_root or "results/fusion/embeddings (in-repo default)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = FUSION_ROOT / experiment / config.name
    collected = []
    for seed in seeds:
        data = load_views(seed, root=embeddings_root)
        for strategy in strategies:
            collected.append(train_one(
                strategy, seed, data, config, device,
                out_root / strategy / f"seed_{seed}", overwrite=overwrite))
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="stable", choices=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--strategies", nargs="+", default=["concat", "gated", "weighted"],
                        choices=list(STRATEGIES))
    parser.add_argument("--experiment", default="pairwise_v2",
                        help="Output group under results/fusion/. v1 lives in 'pairwise'.")
    parser.add_argument("--embeddings-root", type=Path, default=None,
                        help="Directory holding {semantic,temporal}/seed_*/{train,val,test}.npz. "
                             "Defaults to the fetched snapshot cache when present.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute runs whose results.json already exists.")
    args = parser.parse_args()

    if args.experiment == "pairwise":
        parser.error("'pairwise' holds the v1 results; choose another --experiment name.")

    run(CONFIGS[args.config], args.seeds, args.strategies,
        experiment=args.experiment, embeddings_root=args.embeddings_root,
        overwrite=args.overwrite)


if __name__ == "__main__":
    main()
