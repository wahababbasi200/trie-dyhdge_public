"""
random_forest_model.py
----------------------
Random Forest baseline for fraud detection.
Ensemble of decision trees with balanced class weights.

Reference: Yu et al., "Credit Card Fraud Detection Using Advanced
Transformer Model" (2024) — ensemble methods (XGBoost, RF) are strong
baselines for tabular fraud data.
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class RandomForestFraudModel:
    """Random Forest wrapper with fraud-detection-specific defaults."""

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 12,
        min_samples_leaf: int = 5,
        max_features: str = "sqrt",
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.model: Optional[RandomForestClassifier] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> "RandomForestFraudModel":
        """
        Train Random Forest with balanced class weights.
        Validation set is accepted for API consistency but not used
        (RF has no built-in early stopping).
        """
        n_pos = int(y_train.sum())
        n_neg = len(y_train) - n_pos
        logger.info(
            "Training Random Forest: %d samples, %d fraud (%.3f%%)",
            len(y_train), n_pos, 100 * n_pos / len(y_train),
        )

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)
        logger.info("Random Forest training complete.")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probabilities for positive class."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self, feature_names: list) -> pd.DataFrame:
        """Return feature importances sorted by Gini importance."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        importance = self.model.feature_importances_
        df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)
        return df.reset_index(drop=True)

    def save(self, path: str) -> None:
        """Save model."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model}, save_path)
        logger.info("Model saved to %s", path)

    def load(self, path: str) -> "RandomForestFraudModel":
        """Load model."""
        data = joblib.load(path)
        self.model = data["model"]
        logger.info("Model loaded from %s", path)
        return self
