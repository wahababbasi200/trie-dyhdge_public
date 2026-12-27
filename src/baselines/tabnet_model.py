"""
tabnet_model.py
---------------
TabNet baseline for fraud detection.
Attention-based deep tabular model that provides interpretable
feature importance via learned attention masks.

Reference: Arik & Pfister, "TabNet: Attentive Interpretable Tabular
Learning" (2021). Used in Yu et al. (2024) for credit card fraud
detection, achieving 0.93 F1 on balanced data.

Requires: pip install pytorch-tabnet
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class TabNetFraudModel:
    """TabNet wrapper for fraud detection with class-imbalance handling."""

    def __init__(
        self,
        n_d: int = 64,
        n_a: int = 64,
        n_steps: int = 5,
        gamma: float = 1.5,
        lambda_sparse: float = 1e-3,
        lr: float = 0.02,
        scheduler_step_size: int = 10,
        scheduler_gamma: float = 0.9,
        seed: int = 42,
    ):
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.lambda_sparse = lambda_sparse
        self.lr = lr
        self.scheduler_step_size = scheduler_step_size
        self.scheduler_gamma = scheduler_gamma
        self.seed = seed
        self.model = None
        self._feature_importances = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        max_epochs: int = 100,
        patience: int = 10,
        batch_size: int = 1024,
    ) -> "TabNetFraudModel":
        """
        Train TabNet with early stopping on validation loss.

        Uses class weights to handle the extreme imbalance in PaySim
        (~770:1 ratio). TabNet's built-in weighted sampling is used.
        """
        from pytorch_tabnet.tab_model import TabNetClassifier

        n_pos = int(y_train.sum())
        n_neg = len(y_train) - n_pos
        weight_pos = n_neg / max(n_pos, 1)

        logger.info(
            "Training TabNet: %d samples, %d fraud (%.3f%%), "
            "weight_pos=%.1f, n_steps=%d, n_d=%d, n_a=%d",
            len(y_train), n_pos, 100 * n_pos / len(y_train),
            weight_pos, self.n_steps, self.n_d, self.n_a,
        )

        import torch.optim.lr_scheduler as lr_sched

        self.model = TabNetClassifier(
            n_d=self.n_d,
            n_a=self.n_a,
            n_steps=self.n_steps,
            gamma=self.gamma,
            lambda_sparse=self.lambda_sparse,
            optimizer_params={"lr": self.lr},
            scheduler_params={
                "step_size": self.scheduler_step_size,
                "gamma": self.scheduler_gamma,
            },
            scheduler_fn=lr_sched.StepLR,
            seed=self.seed,
            verbose=1,
        )

        self.model.fit(
            X_train=X_train.astype(np.float32),
            y_train=y_train.astype(np.int64),
            eval_set=[(X_val.astype(np.float32), y_val.astype(np.int64))],
            eval_name=["val"],
            eval_metric=["auc"],
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            weights=1,  # auto-balanced sampling by inverse class frequency
        )

        # Store attention-based feature importances
        self._feature_importances = self.model.feature_importances_

        logger.info(
            "TabNet training complete. Best epoch: %d",
            self.model.best_epoch if hasattr(self.model, "best_epoch") else -1,
        )

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probabilities for positive class."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        proba = self.model.predict_proba(X.astype(np.float32))
        return proba[:, 1]

    def feature_importance(self, feature_names: list) -> "pd.DataFrame":
        """Return TabNet attention-based feature importances."""
        import pandas as pd

        if self._feature_importances is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        df = pd.DataFrame({
            "feature": feature_names,
            "importance": self._feature_importances,
        }).sort_values("importance", ascending=False)
        return df.reset_index(drop=True)

    def explain(self, X: np.ndarray) -> np.ndarray:
        """
        Return per-sample aggregate attention masks (interpretability).
        Shape: (n_samples, n_features)
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        # explain() returns (M_explain, masks_dict) where M_explain is the
        # pre-computed aggregate importance matrix across all attention steps
        M_explain, _ = self.model.explain(X.astype(np.float32))
        return M_explain

    def save(self, path: str) -> None:
        """Save TabNet model."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(save_path))
        logger.info("Model saved to %s", path)

    def load(self, path: str) -> "TabNetFraudModel":
        """Load TabNet model."""
        from pytorch_tabnet.tab_model import TabNetClassifier
        self.model = TabNetClassifier()
        self.model.load_model(path)
        self._feature_importances = self.model.feature_importances_
        logger.info("Model loaded from %s", path)
        return self
