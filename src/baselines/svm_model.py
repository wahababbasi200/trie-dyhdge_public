"""
svm_model.py
------------
Support Vector Machine baseline for fraud detection.
Uses LinearSVC (liblinear, O(n)) for scalability on large datasets,
wrapped with CalibratedClassifierCV for probability estimates
needed by ROC/PR curve computation.

Reference: Yu et al., "Credit Card Fraud Detection Using Advanced
Transformer Model" (2024) — SVM achieves 0.91 F1 on balanced credit
card data.
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)


class SVMFraudModel:
    """SVM wrapper with fraud-detection-specific defaults.

    Uses LinearSVC instead of SVC for O(n) training complexity.
    CalibratedClassifierCV provides predict_proba via Platt scaling.
    """

    def __init__(
        self,
        C: float = 1.0,
        seed: int = 42,
        **kwargs,
    ):
        self.C = C
        self.seed = seed
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[CalibratedClassifierCV] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> "SVMFraudModel":
        """
        Fit scaler on training data and train LinearSVC.
        Validation set is accepted for API consistency but not used.
        """
        n_pos = int(y_train.sum())
        logger.info(
            "Training LinearSVC: %d samples, %d fraud (%.3f%%)",
            len(y_train), n_pos, 100 * n_pos / len(y_train),
        )

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        base_svm = LinearSVC(
            C=self.C,
            class_weight="balanced",
            max_iter=5000,
            random_state=self.seed,
            dual="auto",
        )
        # Wrap with calibration for predict_proba (3-fold Platt scaling)
        self.model = CalibratedClassifierCV(base_svm, cv=3)
        self.model.fit(X_train_scaled, y_train)
        logger.info("LinearSVC training complete.")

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

    def load(self, path: str) -> "SVMFraudModel":
        """Load model and scaler."""
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        logger.info("Model loaded from %s", path)
        return self
