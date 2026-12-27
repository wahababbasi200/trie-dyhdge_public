"""
train.py
--------
Training pipeline for tabular baselines:
  - Traditional ML: XGBoost, Logistic Regression, SVM, Random Forest
  - Deep tabular:   TabNet, FTTransformer

Runs multi-seed experiments with Optuna hyperparameter tuning (for XGBoost),
logging results in the same format as temporal/semantic encoders for fair comparison.

Usage:
    python -m src.baselines.train
    python -m src.baselines.train --model xgboost --seeds 42 123 456 --tune
    python -m src.baselines.train --model svm --seeds 42 123 456
    python -m src.baselines.train --model random_forest --seeds 42 123 456
    python -m src.baselines.train --model tabnet --seeds 42 123 456
    python -m src.baselines.train --model fttransformer --seeds 42 123 456
    python -m src.baselines.train --model all --seeds 42 123 456 --tune
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# ── Project root on sys.path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.feature_engineering import prepare_baseline_data, get_feature_names
from src.baselines.xgboost_model import XGBoostFraudModel
from src.baselines.logistic_model import LogisticFraudModel
from src.baselines.svm_model import SVMFraudModel
from src.baselines.random_forest_model import RandomForestFraudModel
from src.baselines.tabnet_model import TabNetFraudModel
from src.baselines.fttransformer_model import FTTransformerFraudModel
from src.semantic_encoder.training.evaluate import compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
from src import datasets as dataset_registry

logger = logging.getLogger(__name__)

# Set by main(); the skip guard needs to know which inputs to check against.
ACTIVE_DATASET = "paysim"

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR = PROJECT_ROOT / "results" / "baselines"
ALL_SEEDS = [42, 123, 456, 256, 789]


# ── Config loading ───────────────────────────────────────���──────────────────
def _load_config() -> dict:
    config_path = PROJECT_ROOT / "configs" / "experiment_config.yaml"
    if config_path.exists():
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}
    return cfg


# ── Optuna tuning for XGBoost ─────────────────────────────────────────────────

def tune_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
    n_trials: int = 50,
) -> Dict:
    """
    Bayesian hyperparameter optimization with Optuna.
    Maximizes validation PR-AUC.

    Returns
    -------
    best_params : dict of optimal hyperparameters
    """
    import optuna
    from sklearn.metrics import average_precision_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / max(n_pos, 1)

    def objective(trial):
        params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight": scale_pos_weight,
            "random_state": seed,
        }

        import xgboost as xgb
        model = xgb.XGBClassifier(
            **params,
            early_stopping_rounds=30,
            verbosity=0,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        y_score = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_score)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_params["scale_pos_weight"] = scale_pos_weight
    best_params["objective"] = "binary:logistic"
    best_params["eval_metric"] = "aucpr"
    best_params["tree_method"] = "hist"

    logger.info("Optuna tuning complete (%d trials)", n_trials)
    logger.info("  Best val PR-AUC: %.4f", study.best_value)
    logger.info("  Best params: %s", json.dumps(best_params, indent=2))

    return best_params


# ── Single experiment run ─────────────────────────────────────────────────────

def run_xgboost_experiment(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    params: Optional[Dict] = None,
) -> Dict:
    """Run a single XGBoost experiment for one seed."""
    run_name = f"xgboost_seed{seed}"
    adir = RESULTS_DIR / "xgboost" / "model_artifacts" / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"

    # Skip if already completed
    from src.provenance import prepare_run, atomic_json, training_artifacts
    run_config = {k: v for k, v in locals().copy().items()
                  if k in ("seed", "params", "C", "n_estimators", "max_depth", "cfg", "tabnet_cfg", "ft_cfg", "ftt_cfg", "kernel", "gamma")}
    provenance = prepare_run(adir, ACTIVE_DATASET, run_config)
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, ACTIVE_DATASET, run_name)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name, metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    # Train
    model = XGBoostFraudModel(params=params, seed=seed)
    model.fit(X_train, y_train, X_val, y_val)

    # Evaluate on validation (find optimal threshold)
    y_score_val = model.predict_proba(X_val)
    val_metrics = compute_metrics(y_val, y_score_val)

    # Evaluate on test (apply validation threshold)
    y_score_test = model.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, y_score_test, threshold=val_metrics["threshold"])

    # Combine metrics
    all_metrics = {}
    for k, v in val_metrics.items():
        all_metrics[f"val_{k}"] = v
    for k, v in test_metrics.items():
        all_metrics[f"test_{k}"] = v

    # Log results
    logger.info(
        "[val]  PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        val_metrics["pr_auc"], val_metrics["roc_auc"],
        val_metrics["f1"], val_metrics["precision"], val_metrics["recall"],
    )
    logger.info(
        "[test] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        test_metrics["pr_auc"], test_metrics["roc_auc"],
        test_metrics["f1"], test_metrics["precision"], test_metrics["recall"],
    )

    # Save model and feature importance
    model.save(str(adir / "xgboost_model.json"))
    importance_df = model.feature_importance(feature_names)
    importance_df.to_csv(adir / "feature_importance.csv", index=False)

    # Save results
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)

    logger.info("DONE   %s", run_name)
    return all_metrics


def run_logistic_experiment(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
) -> Dict:
    """Run a single Logistic Regression experiment for one seed."""
    run_name = f"logistic_seed{seed}"
    adir = RESULTS_DIR / "logistic_regression" / "model_artifacts" / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"

    # Skip if already completed
    from src.provenance import prepare_run, atomic_json, training_artifacts
    run_config = {k: v for k, v in locals().copy().items()
                  if k in ("seed", "params", "C", "n_estimators", "max_depth", "cfg", "tabnet_cfg", "ft_cfg", "ftt_cfg", "kernel", "gamma")}
    provenance = prepare_run(adir, ACTIVE_DATASET, run_config)
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, ACTIVE_DATASET, run_name)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name, metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    # Train
    model = LogisticFraudModel(C=C, seed=seed)
    model.fit(X_train, y_train)

    # Evaluate on validation (find optimal threshold)
    y_score_val = model.predict_proba(X_val)
    val_metrics = compute_metrics(y_val, y_score_val)

    # Evaluate on test (apply validation threshold)
    y_score_test = model.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, y_score_test, threshold=val_metrics["threshold"])

    # Combine metrics
    all_metrics = {}
    for k, v in val_metrics.items():
        all_metrics[f"val_{k}"] = v
    for k, v in test_metrics.items():
        all_metrics[f"test_{k}"] = v

    # Log results
    logger.info(
        "[val]  PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        val_metrics["pr_auc"], val_metrics["roc_auc"],
        val_metrics["f1"], val_metrics["precision"], val_metrics["recall"],
    )
    logger.info(
        "[test] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        test_metrics["pr_auc"], test_metrics["roc_auc"],
        test_metrics["f1"], test_metrics["precision"], test_metrics["recall"],
    )

    # Save model
    model.save(str(adir / "logistic_model.joblib"))

    # Save results
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)

    logger.info("DONE   %s", run_name)
    return all_metrics


def run_svm_experiment(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
) -> Dict:
    """Run a single SVM (LinearSVC) experiment for one seed."""
    run_name = f"svm_seed{seed}"
    adir = RESULTS_DIR / "svm" / "model_artifacts" / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"

    from src.provenance import prepare_run, atomic_json, training_artifacts
    run_config = {k: v for k, v in locals().copy().items()
                  if k in ("seed", "params", "C", "n_estimators", "max_depth", "cfg", "tabnet_cfg", "ft_cfg", "ftt_cfg", "kernel", "gamma")}
    provenance = prepare_run(adir, ACTIVE_DATASET, run_config)
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, ACTIVE_DATASET, run_name)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name, metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    model = SVMFraudModel(C=C, seed=seed)
    model.fit(X_train, y_train)

    y_score_val = model.predict_proba(X_val)
    val_metrics = compute_metrics(y_val, y_score_val)

    y_score_test = model.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, y_score_test, threshold=val_metrics["threshold"])

    all_metrics = {}
    for k, v in val_metrics.items():
        all_metrics[f"val_{k}"] = v
    for k, v in test_metrics.items():
        all_metrics[f"test_{k}"] = v

    logger.info(
        "[val]  PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        val_metrics["pr_auc"], val_metrics["roc_auc"],
        val_metrics["f1"], val_metrics["precision"], val_metrics["recall"],
    )
    logger.info(
        "[test] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        test_metrics["pr_auc"], test_metrics["roc_auc"],
        test_metrics["f1"], test_metrics["precision"], test_metrics["recall"],
    )

    model.save(str(adir / "svm_model.joblib"))
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)

    logger.info("DONE   %s", run_name)
    return all_metrics


def run_random_forest_experiment(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    n_estimators: int = 500,
    max_depth: int = 12,
    min_samples_leaf: int = 5,
    max_features: str = "sqrt",
) -> Dict:
    """Run a single Random Forest experiment for one seed."""
    run_name = f"random_forest_seed{seed}"
    adir = RESULTS_DIR / "random_forest" / "model_artifacts" / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"

    from src.provenance import prepare_run, atomic_json, training_artifacts
    run_config = {k: v for k, v in locals().copy().items()
                  if k in ("seed", "params", "C", "n_estimators", "max_depth", "cfg", "tabnet_cfg", "ft_cfg", "ftt_cfg", "kernel", "gamma")}
    provenance = prepare_run(adir, ACTIVE_DATASET, run_config)
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, ACTIVE_DATASET, run_name)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name, metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    model = RandomForestFraudModel(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, max_features=max_features,
        seed=seed,
    )
    model.fit(X_train, y_train)

    y_score_val = model.predict_proba(X_val)
    val_metrics = compute_metrics(y_val, y_score_val)

    y_score_test = model.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, y_score_test, threshold=val_metrics["threshold"])

    all_metrics = {}
    for k, v in val_metrics.items():
        all_metrics[f"val_{k}"] = v
    for k, v in test_metrics.items():
        all_metrics[f"test_{k}"] = v

    logger.info(
        "[val]  PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        val_metrics["pr_auc"], val_metrics["roc_auc"],
        val_metrics["f1"], val_metrics["precision"], val_metrics["recall"],
    )
    logger.info(
        "[test] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        test_metrics["pr_auc"], test_metrics["roc_auc"],
        test_metrics["f1"], test_metrics["precision"], test_metrics["recall"],
    )

    model.save(str(adir / "rf_model.joblib"))
    importance_df = model.feature_importance(feature_names)
    importance_df.to_csv(adir / "feature_importance.csv", index=False)
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)

    logger.info("DONE   %s", run_name)
    return all_metrics


def run_tabnet_experiment(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    tabnet_cfg: Optional[Dict] = None,
) -> Dict:
    """Run a single TabNet experiment for one seed."""
    run_name = f"tabnet_seed{seed}"
    adir = RESULTS_DIR / "tabnet" / "model_artifacts" / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"

    from src.provenance import prepare_run, atomic_json, training_artifacts
    run_config = {k: v for k, v in locals().copy().items()
                  if k in ("seed", "params", "C", "n_estimators", "max_depth", "cfg", "tabnet_cfg", "ft_cfg", "ftt_cfg", "kernel", "gamma")}
    provenance = prepare_run(adir, ACTIVE_DATASET, run_config)
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, ACTIVE_DATASET, run_name)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name, metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    tcfg = tabnet_cfg or {}
    model = TabNetFraudModel(
        n_d=tcfg.get("n_d", 64),
        n_a=tcfg.get("n_a", 64),
        n_steps=tcfg.get("n_steps", 5),
        gamma=tcfg.get("gamma", 1.5),
        lambda_sparse=tcfg.get("lambda_sparse", 1e-3),
        lr=tcfg.get("lr", 0.02),
        seed=seed,
    )
    model.fit(
        X_train, y_train, X_val, y_val,
        max_epochs=tcfg.get("max_epochs", 100),
        patience=tcfg.get("patience", 10),
        batch_size=tcfg.get("batch_size", 1024),
    )

    y_score_val = model.predict_proba(X_val)
    val_metrics = compute_metrics(y_val, y_score_val)

    y_score_test = model.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, y_score_test, threshold=val_metrics["threshold"])

    all_metrics = {}
    for k, v in val_metrics.items():
        all_metrics[f"val_{k}"] = v
    for k, v in test_metrics.items():
        all_metrics[f"test_{k}"] = v

    logger.info(
        "[val]  PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        val_metrics["pr_auc"], val_metrics["roc_auc"],
        val_metrics["f1"], val_metrics["precision"], val_metrics["recall"],
    )
    logger.info(
        "[test] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        test_metrics["pr_auc"], test_metrics["roc_auc"],
        test_metrics["f1"], test_metrics["precision"], test_metrics["recall"],
    )

    model.save(str(adir / "tabnet_model"))
    importance_df = model.feature_importance(feature_names)
    importance_df.to_csv(adir / "feature_importance.csv", index=False)
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)

    logger.info("DONE   %s", run_name)
    return all_metrics


def run_fttransformer_experiment(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    ftt_cfg: Optional[Dict] = None,
) -> Dict:
    """Run a single FTTransformer experiment for one seed."""
    run_name = f"fttransformer_seed{seed}"
    adir = RESULTS_DIR / "fttransformer" / "model_artifacts" / f"seed_{seed}"
    adir.mkdir(parents=True, exist_ok=True)
    results_file = adir / "results.json"

    from src.provenance import prepare_run, atomic_json, training_artifacts
    run_config = {k: v for k, v in locals().copy().items()
                  if k in ("seed", "params", "C", "n_estimators", "max_depth", "cfg", "tabnet_cfg", "ft_cfg", "ftt_cfg", "kernel", "gamma")}
    provenance = prepare_run(adir, ACTIVE_DATASET, run_config)
    if results_file.exists():
        from src.datasets import assert_artifact_provenance
        # Reusing a completed run is only safe if it says which inputs made it.
        metrics = assert_artifact_provenance(results_file, ACTIVE_DATASET, run_name)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name, metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    fcfg = ftt_cfg or {}
    model = FTTransformerFraudModel(
        d_token=fcfg.get("d_token", 128),
        n_layers=fcfg.get("n_layers", 3),
        n_heads=fcfg.get("n_heads", 8),
        d_ffn=fcfg.get("d_ffn", 256),
        dropout=fcfg.get("dropout", 0.2),
        lr=fcfg.get("lr", 1e-4),
        weight_decay=fcfg.get("weight_decay", 1e-5),
        seed=seed,
    )
    model.fit(
        X_train, y_train, X_val, y_val,
        max_epochs=fcfg.get("max_epochs", 50),
        patience=fcfg.get("patience", 10),
        batch_size=fcfg.get("batch_size", 512),
    )

    y_score_val = model.predict_proba(X_val)
    val_metrics = compute_metrics(y_val, y_score_val)

    y_score_test = model.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, y_score_test, threshold=val_metrics["threshold"])

    all_metrics = {}
    for k, v in val_metrics.items():
        all_metrics[f"val_{k}"] = v
    for k, v in test_metrics.items():
        all_metrics[f"test_{k}"] = v

    logger.info(
        "[val]  PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        val_metrics["pr_auc"], val_metrics["roc_auc"],
        val_metrics["f1"], val_metrics["precision"], val_metrics["recall"],
    )
    logger.info(
        "[test] PR-AUC=%.4f  ROC-AUC=%.4f  F1=%.4f  P=%.4f  R=%.4f",
        test_metrics["pr_auc"], test_metrics["roc_auc"],
        test_metrics["f1"], test_metrics["precision"], test_metrics["recall"],
    )

    model.save(str(adir / "fttransformer_model.pt"))
    all_metrics.update(provenance)
    if provenance:
        all_metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, all_metrics)

    logger.info("DONE   %s", run_name)
    return all_metrics


# ── Aggregate results ─────────────────────────────────────────────────────────

def _aggregate_results(all_results: Dict[str, Dict]) -> Dict:
    """Compute mean/std across seeds for key metrics."""
    if not all_results:
        return {}

    metrics_to_agg = [
        "test_pr_auc", "test_roc_auc", "test_f1",
        "test_precision", "test_recall", "val_pr_auc",
    ]
    summary = {}
    for metric in metrics_to_agg:
        values = [m[metric] for m in all_results.values() if metric in m]
        if values:
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values))

    summary["per_seed"] = all_results
    return summary


def _print_comparison_table(summaries: Dict[str, Dict]) -> None:
    """Print a comparison table across models."""
    print("\n" + "=" * 80)
    print("BASELINE COMPARISON TABLE")
    print("=" * 80)
    header = f"{'Model':<25} {'Test PR-AUC':<18} {'Test ROC-AUC':<18} {'Test F1':<18}"
    print(header)
    print("-" * 80)
    for model_name, summary in summaries.items():
        pr_auc = summary.get("test_pr_auc_mean", float("nan"))
        pr_std = summary.get("test_pr_auc_std", 0)
        roc_auc = summary.get("test_roc_auc_mean", float("nan"))
        roc_std = summary.get("test_roc_auc_std", 0)
        f1 = summary.get("test_f1_mean", float("nan"))
        f1_std = summary.get("test_f1_std", 0)
        print(
            f"{model_name:<25} "
            f"{pr_auc:.4f}±{pr_std:.4f}   "
            f"{roc_auc:.4f}±{roc_std:.4f}   "
            f"{f1:.4f}±{f1_std:.4f}"
        )
    print("=" * 80)

    # Reference: previously reported results
    print("\nReference (from prior experiments):")
    print(f"  {'BiLSTM':<25} 0.9092±0.0182   0.9887±0.0045   0.8479±0.0092")
    print(f"  {'BERT-scratch':<25} 0.8416±0.0015   —               —")
    print(f"  {'TF-IDF':<25} 0.8050±0.0085   —               —")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main(
    model_name: str = "all",
    seeds: Optional[List[int]] = None,
    tune: bool = True,
    n_trials: int = 50,
    dataset: str = "paysim",
) -> None:
    seeds = seeds or ALL_SEEDS
    cfg = _load_config()

    # Every artifact path in this module hangs off RESULTS_DIR. Rebinding it
    # keeps each dataset's runs in its own tree instead of overwriting PaySim's
    # published baselines.
    global RESULTS_DIR
    global ACTIVE_DATASET
    ACTIVE_DATASET = dataset
    if dataset != "paysim":
        RESULTS_DIR = dataset_registry.get(dataset).results_root / "baselines"
    logger.info("Dataset: %s  results -> %s", dataset, RESULTS_DIR)

    # Load and prepare features
    logger.info("Preparing baseline features...")
    data = prepare_baseline_data(cache_features=True, dataset=dataset)
    feature_names = data.feature_names

    logger.info(
        "Feature matrix: train=%s, val=%s, test=%s",
        data.X_train.shape, data.X_val.shape, data.X_test.shape
    )
    logger.info("Feature count: %d", len(feature_names))

    summaries = {}
    run_xgb = model_name in ("xgboost", "all")
    run_lr = model_name in ("logistic_regression", "lr", "all")
    run_svm = model_name in ("svm", "all")
    run_rf = model_name in ("random_forest", "rf", "all")
    run_tabnet = model_name in ("tabnet", "all")
    run_ftt = model_name in ("fttransformer", "ftt", "all")

    # ── XGBoost ───────────────────────────────────────────────────────────────
    if run_xgb:
        logger.info("\n" + "=" * 60)
        logger.info("XGBOOST BASELINE")
        logger.info("=" * 60)

        # Hyperparameter tuning (once, on seed 42)
        tuning_file = RESULTS_DIR / "xgboost" / "tuning_results.json"
        xgb_params = None

        if tune:
            from src.provenance import prepare_run
            prepare_run(tuning_file.parent, dataset, {"stage": "xgboost", "n_trials": n_trials, "tuning_seed": 42})
            if tuning_file.exists():
                logger.info("Loading existing tuning results from %s", tuning_file)
                tuning_data = json.loads(tuning_file.read_text())
                xgb_params = tuning_data["best_params"]
            else:
                logger.info("Running Optuna tuning (%d trials)...", n_trials)
                xgb_params = tune_xgboost(
                    data.X_train, data.y_train,
                    data.X_val, data.y_val,
                    seed=42, n_trials=n_trials,
                )
                # Save tuning results
                tuning_file.parent.mkdir(parents=True, exist_ok=True)
                tuning_file.write_text(json.dumps({
                    "best_params": xgb_params,
                    "n_trials": n_trials,
                    "tuning_seed": 42,
                }, indent=2))
                logger.info("Tuning results saved to %s", tuning_file)

        # Run experiments across seeds
        xgb_results = {}
        for seed in seeds:
            metrics = run_xgboost_experiment(
                seed=seed,
                X_train=data.X_train, y_train=data.y_train,
                X_val=data.X_val, y_val=data.y_val,
                X_test=data.X_test, y_test=data.y_test,
                feature_names=feature_names,
                params=xgb_params,
            )
            xgb_results[f"xgboost_seed{seed}"] = metrics

        # Save summary
        summary = _aggregate_results(xgb_results)
        summary_file = RESULTS_DIR / "xgboost" / "results_summary.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2))
        summaries["XGBoost"] = summary

        logger.info(
            "XGBoost summary: test_pr_auc = %.4f ± %.4f",
            summary.get("test_pr_auc_mean", 0),
            summary.get("test_pr_auc_std", 0),
        )

    # ── Logistic Regression ───────────────────────────────────────────────────
    if run_lr:
        logger.info("\n" + "=" * 60)
        logger.info("LOGISTIC REGRESSION BASELINE")
        logger.info("=" * 60)

        lr_cfg = cfg.get("models", {}).get("logistic_regression", {})
        C = lr_cfg.get("C", 1.0)

        lr_results = {}
        for seed in seeds:
            metrics = run_logistic_experiment(
                seed=seed,
                X_train=data.X_train, y_train=data.y_train,
                X_val=data.X_val, y_val=data.y_val,
                X_test=data.X_test, y_test=data.y_test,
                C=C,
            )
            lr_results[f"logistic_seed{seed}"] = metrics

        # Save summary
        summary = _aggregate_results(lr_results)
        summary_file = RESULTS_DIR / "logistic_regression" / "results_summary.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2))
        summaries["Logistic Regression"] = summary

        logger.info(
            "Logistic Regression summary: test_pr_auc = %.4f ± %.4f",
            summary.get("test_pr_auc_mean", 0),
            summary.get("test_pr_auc_std", 0),
        )

    # ── SVM ───────────────────────────────────────────────────────────────────
    if run_svm:
        logger.info("\n" + "=" * 60)
        logger.info("SVM BASELINE")
        logger.info("=" * 60)

        svm_cfg = cfg.get("models", {}).get("svm", {})

        svm_results = {}
        for seed in seeds:
            metrics = run_svm_experiment(
                seed=seed,
                X_train=data.X_train, y_train=data.y_train,
                X_val=data.X_val, y_val=data.y_val,
                X_test=data.X_test, y_test=data.y_test,
                C=svm_cfg.get("C", 1.0),
            )
            svm_results[f"svm_seed{seed}"] = metrics

        summary = _aggregate_results(svm_results)
        summary_file = RESULTS_DIR / "svm" / "results_summary.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2))
        summaries["SVM"] = summary

        logger.info(
            "SVM summary: test_pr_auc = %.4f ± %.4f",
            summary.get("test_pr_auc_mean", 0),
            summary.get("test_pr_auc_std", 0),
        )

    # ── Random Forest ─────────────────────────────────────────────────────────
    if run_rf:
        logger.info("\n" + "=" * 60)
        logger.info("RANDOM FOREST BASELINE")
        logger.info("=" * 60)

        rf_cfg = cfg.get("models", {}).get("random_forest", {})

        rf_results = {}
        for seed in seeds:
            metrics = run_random_forest_experiment(
                seed=seed,
                X_train=data.X_train, y_train=data.y_train,
                X_val=data.X_val, y_val=data.y_val,
                X_test=data.X_test, y_test=data.y_test,
                feature_names=feature_names,
                n_estimators=rf_cfg.get("n_estimators", 500),
                max_depth=rf_cfg.get("max_depth", 12),
                min_samples_leaf=rf_cfg.get("min_samples_leaf", 5),
                max_features=rf_cfg.get("max_features", "sqrt"),
            )
            rf_results[f"rf_seed{seed}"] = metrics

        summary = _aggregate_results(rf_results)
        summary_file = RESULTS_DIR / "random_forest" / "results_summary.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2))
        summaries["Random Forest"] = summary

        logger.info(
            "Random Forest summary: test_pr_auc = %.4f ± %.4f",
            summary.get("test_pr_auc_mean", 0),
            summary.get("test_pr_auc_std", 0),
        )

    # ── TabNet ────────────────────────────────────────────────────────────────
    if run_tabnet:
        logger.info("\n" + "=" * 60)
        logger.info("TABNET BASELINE")
        logger.info("=" * 60)

        tabnet_cfg = cfg.get("models", {}).get("tabnet", {})

        tabnet_results = {}
        for seed in seeds:
            metrics = run_tabnet_experiment(
                seed=seed,
                X_train=data.X_train, y_train=data.y_train,
                X_val=data.X_val, y_val=data.y_val,
                X_test=data.X_test, y_test=data.y_test,
                feature_names=feature_names,
                tabnet_cfg=tabnet_cfg,
            )
            tabnet_results[f"tabnet_seed{seed}"] = metrics

        summary = _aggregate_results(tabnet_results)
        summary_file = RESULTS_DIR / "tabnet" / "results_summary.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2))
        summaries["TabNet"] = summary

        logger.info(
            "TabNet summary: test_pr_auc = %.4f ± %.4f",
            summary.get("test_pr_auc_mean", 0),
            summary.get("test_pr_auc_std", 0),
        )

    # ── FTTransformer ─────────────────────────────────────────────────────────
    if run_ftt:
        logger.info("\n" + "=" * 60)
        logger.info("FTTRANSFORMER BASELINE")
        logger.info("=" * 60)

        ftt_cfg = cfg.get("models", {}).get("fttransformer", {})

        ftt_results = {}
        for seed in seeds:
            metrics = run_fttransformer_experiment(
                seed=seed,
                X_train=data.X_train, y_train=data.y_train,
                X_val=data.X_val, y_val=data.y_val,
                X_test=data.X_test, y_test=data.y_test,
                ftt_cfg=ftt_cfg,
            )
            ftt_results[f"ftt_seed{seed}"] = metrics

        summary = _aggregate_results(ftt_results)
        summary_file = RESULTS_DIR / "fttransformer" / "results_summary.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2))
        summaries["FTTransformer"] = summary

        logger.info(
            "FTTransformer summary: test_pr_auc = %.4f ± %.4f",
            summary.get("test_pr_auc_mean", 0),
            summary.get("test_pr_auc_std", 0),
        )

    # ── Comparison table ──────────────────────────────────────────────────────
    if summaries:
        _print_comparison_table(summaries)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train tabular baselines for fraud detection"
    )
    parser.add_argument(
        "--model", type=str, default="all",
        choices=[
            "xgboost", "logistic_regression", "lr",
            "svm", "random_forest", "rf",
            "tabnet", "fttransformer", "ftt",
            "all",
        ],
        help="Which model to train (default: all)",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=ALL_SEEDS,
        help="Random seeds to use (default: 42 123 456 256 789)",
    )
    parser.add_argument(
        "--tune", action="store_true", default=True,
        help="Run Optuna hyperparameter tuning for XGBoost (default: True)",
    )
    parser.add_argument(
        "--no-tune", dest="tune", action="store_false",
        help="Skip Optuna tuning, use default params",
    )
    parser.add_argument(
        "--n-trials", type=int, default=50,
        help="Number of Optuna trials (default: 50)",
    )
    parser.add_argument(
        "--dataset", type=str, default="paysim",
        help="Which prepared dataset to train on (default: paysim)",
    )

    args = parser.parse_args()
    main(
        model_name=args.model,
        seeds=args.seeds,
        tune=args.tune,
        n_trials=args.n_trials,
        dataset=args.dataset,
    )
