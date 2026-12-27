"""
xgboost_model.py
----------------
XGBoost binary classifier wrapper for fraud detection baseline.
Handles class imbalance via scale_pos_weight and uses early stopping
on validation PR-AUC.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

logger = logging.getLogger(__name__)


class XGBoostFraudModel:
    """XGBoost wrapper with fraud-detection-specific defaults."""

    def __init__(self, params: Optional[Dict] = None, seed: int = 42):
        self.seed = seed
        self.params = params or self._default_params()
        self.params["random_state"] = seed
        self.model: Optional[xgb.XGBClassifier] = None

    def _default_params(self) -> Dict:
        return {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 500,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "gamma": 0.0,
            "reg_alpha": 1e-6,
            "reg_lambda": 1.0,
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        early_stopping_rounds: int = 30,
    ) -> "XGBoostFraudModel":
        """
        Train XGBoost with early stopping on validation AUCPR.

        The scale_pos_weight is computed from the training labels to handle
        class imbalance (~770:1 ratio in PaySim).
        """
        n_pos = int(y_train.sum())
        n_neg = len(y_train) - n_pos
        scale_pos_weight = n_neg / max(n_pos, 1)

        params = {**self.params, "scale_pos_weight": scale_pos_weight}

        logger.info(
            "Training XGBoost: %d samples, %d fraud (%.3f%%), scale_pos_weight=%.1f",
            len(y_train), n_pos, 100 * n_pos / len(y_train), scale_pos_weight
        )

        self.model = xgb.XGBClassifier(
            **params,
            early_stopping_rounds=early_stopping_rounds,
            verbosity=0,
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        best_iteration = self.model.best_iteration
        best_score = self.model.best_score
        logger.info(
            "Training complete. Best iteration: %d, Best val AUCPR: %.4f",
            best_iteration, best_score
        )

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probabilities for positive class."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self, feature_names: list) -> pd.DataFrame:
        """Return feature importances sorted by gain."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        importance = self.model.get_booster().get_score(
            importance_type="gain"
        )
        # Map f0, f1, ... to actual feature names
        rows = []
        for fname, score in importance.items():
            idx = int(fname.replace("f", ""))
            rows.append({"feature": feature_names[idx], "importance": score})

        df = pd.DataFrame(rows).sort_values("importance", ascending=False)
        return df.reset_index(drop=True)

    def save(self, path: str) -> None:
        """Save model to JSON format."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(path)
        logger.info("Model saved to %s", path)

    def load(self, path: str) -> "XGBoostFraudModel":
        """Load model from JSON format."""
        self.model = xgb.XGBClassifier()
        self.model.load_model(path)
        logger.info("Model loaded from %s", path)
        return self
