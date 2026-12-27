"""
logistic_model.py
-----------------
Logistic Regression baseline for fraud detection.
Provides a linear reference point to demonstrate the value of
non-linear models (XGBoost) and sequential models (BiLSTM).

Uses StandardScaler fitted on training data only (anti-leakage).
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class LogisticFraudModel:
    """Logistic Regression with balanced class weights and feature scaling."""

    def __init__(self, C: float = 1.0, max_iter: int = 1000, seed: int = 42):
        self.C = C
        self.max_iter = max_iter
        self.seed = seed
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[LogisticRegression] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> "LogisticFraudModel":
        """
        Fit scaler on training data and train logistic regression.
        Validation set is accepted for API consistency but not used for
        early stopping (LR has no such mechanism).
        """
        n_pos = int(y_train.sum())
        n_neg = len(y_train) - n_pos
        logger.info(
            "Training Logistic Regression: %d samples, %d fraud (%.3f%%)",
            len(y_train), n_pos, 100 * n_pos / len(y_train)
        )

        # Fit scaler on training data only
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        self.model = LogisticRegression(
            C=self.C,
            penalty="l2",
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=self.seed,
            solver="lbfgs",
        )
        self.model.fit(X_train_scaled, y_train)
        logger.info("Logistic Regression training complete.")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probabilities for positive class."""
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def save(self, path: str) -> None:
        """Save model and scaler."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler}, save_path)
        logger.info("Model saved to %s", path)

    def load(self, path: str) -> "LogisticFraudModel":
        """Load model and scaler."""
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        logger.info("Model loaded from %s", path)
        return self
