"""
train.py
--------
Training pipeline for the BiLSTM temporal encoder.

Runs multi-seed experiments with early stopping on validation PR-AUC,
logging everything to MLflow (optional). Mirrors the semantic encoder's
training conventions for fair comparison.

Usage:
    python -m src.temporal_encoder.training.train
    python -m src.temporal_encoder.training.train --seeds 42 123 456
    python -m src.temporal_encoder.training.train --seeds 42 --no-mlflow
    python -m src.temporal_encoder.training.train --seeds 123 456 --no-mlflow
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

# ── Project root on sys.path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.temporal_encoder.data.sequence_builder import (
    FEATURE_DIM,
    MAX_TRANSACTIONS,
    SequenceData,
    prepare_temporal_data,
)
from src.temporal_encoder.models.bilstm_model import (
    BiLSTMClassifier,
    save_model,
)

# Reuse the evaluate module from semantic encoder for consistent metrics
from src.semantic_encoder.training.evaluate import (
    compute_metrics,
    find_optimal_threshold,
    format_results_table,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
from src import datasets as dataset_registry

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_PATH = PROJECT_ROOT / "dataset" / "paysim.csv"
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "temporal"
ARTIFACTS_PATH = PROJECT_ROOT / "results" / "temporal_encoder" / "model_artifacts"
RESULTS_DIR = PROJECT_ROOT / "results" / "temporal_encoder"

ALL_SEEDS = [42, 123, 456, 256, 789]


# ── Config loading ──────────────────────────────────────────────────────────
def _load_config() -> dict:
    """Load experiment config, with defaults for temporal encoder."""
    config_path = PROJECT_ROOT / "configs" / "experiment_config.yaml"
    if config_path.exists():
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}
    return cfg


# ── Dataset ──────────────────────────────────────────────────────────────────

class TemporalSequenceDataset(Dataset):
    """PyTorch Dataset wrapping padded sequence arrays."""

    def __init__(self, data: SequenceData) -> None:
        self.sequences = torch.tensor(data.sequences, dtype=torch.float32)
        self.lengths = torch.tensor(data.lengths, dtype=torch.long)
        self.labels = torch.tensor(data.labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "sequences": self.sequences[idx],
            "lengths": self.lengths[idx],
            "labels": self.labels[idx],
        }


# ── Training ─────────────────────────────────────────────────────────────────

def train_bilstm(
    train_data: SequenceData,
    val_data: SequenceData,
    cfg: dict,
    seed: int,
    device: torch.device,
) -> Tuple[BiLSTMClassifier, Dict]:
    """
    Train a BiLSTMClassifier with early stopping on validation PR-AUC.

    Returns
    -------
    best_model : BiLSTMClassifier with best checkpoint weights
    history : dict with train_loss, val_pr_auc, best_epoch, best_val_pr_auc
    """
    # Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Hyperparameters
    bilstm_cfg = cfg.get("models", {}).get("bilstm", {})
    mlp_cfg = cfg.get("models", {}).get("downstream_mlp", {})
    train_cfg = cfg.get("models", {}).get("training", {})

    hidden_size = bilstm_cfg.get("hidden_size", 128)
    num_layers = bilstm_cfg.get("num_layers", 2)
    output_dim = bilstm_cfg.get("output_dim", 128)
    lstm_dropout = bilstm_cfg.get("dropout", 0.2)
    mlp_hidden = mlp_cfg.get("hidden_dims", [256, 128])
    mlp_dropout = mlp_cfg.get("dropout", 0.3)

    batch_size = train_cfg.get("batch_size", 128)
    max_epochs = bilstm_cfg.get("max_epochs", 50)
    patience = train_cfg.get("early_stopping_patience", 5)
    lr = bilstm_cfg.get("lr", 1e-3)

    # Class imbalance weight
    n_pos = int(train_data.labels.sum())
    n_neg = int(len(train_data.labels) - n_pos)
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32).to(device)
    logger.info("pos_weight=%.2f (n_pos=%d, n_neg=%d)", pos_weight.item(), n_pos, n_neg)

    # Model. Input width comes from the data, not a module constant: PaySim is
    # 12-d and IBM-AML is 31-d.
    model = BiLSTMClassifier(
        input_dim=train_data.sequences.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_dim=output_dim,
        lstm_dropout=lstm_dropout,
        mlp_hidden_dims=tuple(mlp_hidden),
        mlp_dropout=mlp_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model params: %d total, %d trainable", total_params, trainable_params)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Data loaders
    train_loader = DataLoader(
        TemporalSequenceDataset(train_data),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_dataset = TemporalSequenceDataset(val_data)

    # Training loop
    best_pr_auc = -1.0
    best_state = None
    best_epoch = 0
    no_improve = 0
    train_losses = []
    val_pr_aucs = []

    for epoch in range(1, max_epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            seqs = batch["sequences"].to(device)
            lens = batch["lengths"]
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(seqs, lens)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(labels)
            n_samples += len(labels)

        epoch_loss /= n_samples
        train_losses.append(epoch_loss)

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_scores = _predict(model, val_dataset, device, batch_size * 2)
        val_pr_auc = float(average_precision_score(val_data.labels, val_scores))
        val_pr_aucs.append(val_pr_auc)

        logger.info(
            "Epoch %3d/%d  loss=%.4f  val_pr_auc=%.4f",
            epoch, max_epochs, epoch_loss, val_pr_auc,
        )

        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(
                    "Early stopping at epoch %d (best val_pr_auc=%.4f at epoch %d)",
                    epoch, best_pr_auc, best_epoch,
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    history = {
        "train_loss": train_losses,
        "val_pr_auc": val_pr_aucs,
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_pr_auc,
    }
    return model, history


def _predict(
    model: BiLSTMClassifier,
    dataset: TemporalSequenceDataset,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Run model inference and return sigmoid probabilities."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_scores = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            seqs = batch["sequences"].to(device)
            lens = batch["lengths"]
            logits = model(seqs, lens)
            scores = torch.sigmoid(logits).cpu().numpy()
            all_scores.append(scores)
    return np.concatenate(all_scores)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_bilstm(
    model: BiLSTMClassifier,
    data: SequenceData,
    device: torch.device,
    batch_size: int = 256,
    threshold: Optional[float] = None,
    split_name: str = "eval",
) -> Dict[str, float]:
    """
    Evaluate the BiLSTM model on a data split.
    Returns metrics dict with keys prefixed by split_name.
    """
    dataset = TemporalSequenceDataset(data)
    y_score = _predict(model, dataset, device, batch_size)
    metrics = compute_metrics(data.labels, y_score, threshold=threshold)

    logger.info(
        "[%s] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f  thr=%.4f",
        split_name,
        metrics["pr_auc"], metrics["roc_auc"], metrics["f1"],
        metrics["precision"], metrics["recall"], metrics["threshold"],
    )
    return {f"{split_name}_{k}": v for k, v in metrics.items()}


# ── Single experiment run ─────────────────────────────────────────────────────

def run_experiment(
    seed: int,
    train_data: SequenceData,
    val_data: SequenceData,
    test_data: SequenceData,
    cfg: dict,
    device: torch.device,
    use_mlflow: bool = True,
    dataset: str = "paysim",
) -> Dict:
    """
    Run one seed experiment. Skips if results.json already exists.
    """
    run_name = f"bilstm_seed{seed}" if dataset == "paysim" else f"bilstm_{dataset}_seed{seed}"
    artifacts = (ARTIFACTS_PATH if dataset == "paysim"
                 else dataset_registry.get(dataset).results_root / "temporal_encoder" / "model_artifacts")
    adir = artifacts / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"

    from src.provenance import prepare_run, atomic_json, training_artifacts
    provenance = prepare_run(adir, dataset, {"seed": seed, "config": cfg})

    # Skip if already completed
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, dataset, run_name)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name,
            metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    # MLflow setup
    mlflow_context = _nullcontext()
    if use_mlflow:
        try:
            from src.semantic_encoder.utils.mlflow_utils import (
                log_metrics,
                log_params,
                setup_mlflow,
                start_run,
            )
            mlflow_cfg = cfg.get("mlflow", {})
            setup_mlflow(
                tracking_uri=mlflow_cfg.get("tracking_uri", "file:./mlruns"),
                experiment_name="temporal-encoder-bilstm",
            )
            mlflow_context = start_run(
                run_name,
                tags={"encoder": "temporal", "model": "bilstm", "seed": str(seed)},
            )
        except Exception as e:
            logger.warning("MLflow unavailable, continuing without: %s", e)
            use_mlflow = False

    with mlflow_context:
        if use_mlflow:
            bilstm_cfg = cfg.get("models", {}).get("bilstm", {})
            params = {
                "seed": seed,
                "encoder": "bilstm",
                "device": str(device),
                **{f"bilstm.{k}": v for k, v in bilstm_cfg.items()},
            }
            log_params(params)

        # Train
        model, history = train_bilstm(train_data, val_data, cfg, seed, device)
        save_model(model, str(adir / "bilstm_classifier.pt"))

        # Evaluate
        val_metrics = evaluate_bilstm(model, val_data, device, split_name="val")
        opt_threshold = val_metrics["val_threshold"]
        test_metrics = evaluate_bilstm(
            model, test_data, device, threshold=opt_threshold, split_name="test"
        )

        all_metrics = {**val_metrics, **test_metrics}
        all_metrics["best_epoch"] = history["best_epoch"]
        all_metrics["best_val_pr_auc"] = history["best_val_pr_auc"]

        if use_mlflow:
            log_metrics(all_metrics)

    # Write completion marker
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)

    logger.info(
        "DONE   %s  val_pr_auc=%.4f  test_pr_auc=%.4f",
        run_name,
        all_metrics.get("val_pr_auc", float("nan")),
        all_metrics.get("test_pr_auc", float("nan")),
    )
    return all_metrics


class _nullcontext:
    """Minimal context manager for when MLflow is unavailable."""
    def __enter__(self): return self
    def __exit__(self, *args): pass


# ── Aggregate results ─────────────────────────────────────────────────────────

def _aggregate_results(all_results: Dict[str, Dict]) -> Dict:
    """Compute mean/std across seeds for key metrics."""
    if not all_results:
        return {}

    metrics_to_agg = ["test_pr_auc", "test_roc_auc", "test_f1",
                      "test_precision", "test_recall", "val_pr_auc"]
    summary = {}
    for metric in metrics_to_agg:
        values = [m[metric] for m in all_results.values() if metric in m]
        if values:
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values))

    return summary


# ── Main ──────────────────────────────────────────────────────────────────────

def _load_prebuilt_cache(cache_dir: Path):
    """Load sequences prepared elsewhere.

    PaySim builds its cache inside this module from the raw CSV. Other datasets
    (IBM-AML) are prepared by their own pipeline — `src/ibm_aml/sequences.py`,
    driven by notebook 10 — and write the same layout, so training only has to
    read it.
    """
    import json

    results = {}
    for split in ("train", "val", "test"):
        npz = np.load(cache_dir / f"{split}_sequences.npz")
        with open(cache_dir / f"{split}_account_ids.json") as handle:
            account_ids = json.load(handle)
        results[split] = SequenceData(
            sequences=npz["sequences"], lengths=npz["lengths"],
            labels=npz["labels"], account_ids=account_ids)
    return results["train"], results["val"], results["test"]


def main(
    seeds: Optional[List[int]] = None,
    use_mlflow: bool = True,
    dataset: str = "paysim",
) -> None:
    seeds = seeds or ALL_SEEDS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s  dataset: %s", device, dataset)

    cfg = _load_config()
    bilstm_cfg = cfg.get("models", {}).get("bilstm", {})

    if dataset == "paysim":
        max_txns = bilstm_cfg.get("max_transactions", MAX_TRANSACTIONS)
        split_cfg = cfg.get("data", {}).get("split", {})
        train_data, val_data, test_data, scaler = prepare_temporal_data(
            csv_path=str(DATASET_PATH),
            max_transactions=max_txns,
            train_ratio=split_cfg.get("train_ratio", 0.70),
            val_ratio=split_cfg.get("val_ratio", 0.15),
            cache_dir=str(CACHE_DIR),
        )
    else:
        from src import datasets as dataset_registry
        spec = dataset_registry.get(dataset)
        logger.info("Loading prepared sequences from %s", spec.temporal_cache)
        train_data, val_data, test_data = _load_prebuilt_cache(spec.temporal_cache)
        logger.info("Feature vector: %d-d (%s)", spec.feature_dim,
                    ", ".join(spec.feature_names[:4]) + ", …")
    logger.info(
        "Data ready — train: %d, val: %d, test: %d  (seq_len=%d, feat_dim=%d)",
        len(train_data.labels), len(val_data.labels), len(test_data.labels),
        train_data.sequences.shape[1], train_data.sequences.shape[2],
    )

    # Run experiments
    all_results: Dict[str, Dict] = {}
    failed: List[str] = []

    for seed in seeds:
        run_name = f"bilstm_seed{seed}"
        try:
            metrics = run_experiment(
                seed, train_data, val_data, test_data, cfg, device, use_mlflow,
                dataset=dataset,
            )
            all_results[run_name] = metrics
        except Exception as exc:
            logger.error("FAILED %s: %s", run_name, exc, exc_info=True)
            failed.append(run_name)

    # Summary
    logger.info("\n%s\n%s\n%s", "=" * 70, format_results_table(all_results), "=" * 70)

    # Aggregate and save
    summary = _aggregate_results(all_results)
    summary["per_seed"] = all_results
    results_dir = (RESULTS_DIR if dataset == "paysim"
                   else dataset_registry.get(dataset).results_root / "temporal_encoder")
    summary_path = results_dir / "results_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Results summary saved to %s", summary_path)

    if failed:
        logger.warning("Failed runs: %s", failed)
        raise RuntimeError(f"Training failed for: {', '.join(failed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train BiLSTM temporal encoder for fraud detection"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Random seeds (default: 42 123 456 256 789)")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="Disable MLflow logging")
    parser.add_argument("--dataset", default="paysim",
                        help="paysim builds its cache here; other datasets load "
                             "sequences prepared by their own pipeline")
    args = parser.parse_args()
    main(seeds=args.seeds, use_mlflow=not args.no_mlflow, dataset=args.dataset)
