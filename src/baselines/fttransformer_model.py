"""
fttransformer_model.py
----------------------
Feature Tokenizer Transformer (FTTransformer) baseline for fraud detection.
Self-contained PyTorch implementation following Gorishniy et al.,
"Revisiting Deep Learning Models for Tabular Data" (NeurIPS 2021).

Each numerical feature is independently projected into d-dimensional
embedding space, a learnable [CLS] token is prepended, and the
resulting sequence is passed through a standard Transformer encoder.
The [CLS] output feeds a linear classification head.

Reference: de Graaff, "Applying Fine-Tuning methods to FTTransformer
in Anti Money Laundering applications" (TU Delft, 2024) — uses FTT
on IBM AML dataset with similar architecture.
"""

import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


# ── Model Architecture ───────────────────────────────────────────────────────


class NumericalFeatureTokenizer(nn.Module):
    """Project each scalar feature into d-dimensional embedding space."""

    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.empty(n_features, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = self.weight.shape[1]
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, n_features) -> (batch, n_features, d_token)
        Each feature_i is mapped: x_i * W_i + b_i
        """
        # x: (B, F) -> (B, F, 1) * (F, D) -> (B, F, D)
        return x.unsqueeze(-1) * self.weight[None] + self.bias[None]


class FTTransformerNet(nn.Module):
    """
    Full FTTransformer: feature tokenizer + [CLS] + Transformer encoder + head.
    """

    def __init__(
        self,
        n_features: int,
        d_token: int = 128,
        n_layers: int = 3,
        n_heads: int = 8,
        d_ffn: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_features = n_features
        self.d_token = d_token

        # Feature tokenizer
        self.tokenizer = NumericalFeatureTokenizer(n_features, d_token)

        # Learnable [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_ffn,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers
        )

        # Final layer norm + classification head
        self.head_norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, n_features) -> (batch, 1) logits
        """
        # Tokenize: (B, F) -> (B, F, D)
        tokens = self.tokenizer(x)

        # Prepend [CLS]: (B, 1+F, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)

        # Transformer: (B, 1+F, D) -> (B, 1+F, D)
        tokens = self.transformer(tokens)

        # Extract [CLS] representation
        cls_out = tokens[:, 0]  # (B, D)

        # Classification head
        cls_out = self.head_norm(cls_out)
        logits = self.head(cls_out)  # (B, 1)

        return logits.squeeze(-1)


# ── Training Wrapper ─────────────────────────────────────────────────────────


class FTTransformerFraudModel:
    """Training/inference wrapper for FTTransformer on fraud detection."""

    def __init__(
        self,
        d_token: int = 128,
        n_layers: int = 3,
        n_heads: int = 8,
        d_ffn: int = 256,
        dropout: float = 0.2,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        seed: int = 42,
    ):
        self.d_token = d_token
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ffn = d_ffn
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.model: Optional[FTTransformerNet] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._feature_mean: Optional[np.ndarray] = None
        self._feature_std: Optional[np.ndarray] = None

    def _normalize(
        self, X: np.ndarray, fit: bool = False
    ) -> np.ndarray:
        """Standardize features. Fit statistics on training data only."""
        if fit:
            self._feature_mean = X.mean(axis=0)
            self._feature_std = X.std(axis=0)
            self._feature_std[self._feature_std < 1e-8] = 1.0
        return (X - self._feature_mean) / self._feature_std

    def _make_loader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool,
    ) -> DataLoader:
        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        max_epochs: int = 50,
        patience: int = 10,
        batch_size: int = 512,
    ) -> "FTTransformerFraudModel":
        """
        Train FTTransformer with weighted BCE loss and early stopping
        on validation PR-AUC.
        """
        from sklearn.metrics import average_precision_score

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        n_features = X_train.shape[1]
        n_pos = int(y_train.sum())
        n_neg = len(y_train) - n_pos
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=self.device)

        logger.info(
            "Training FTTransformer: %d samples, %d features, %d fraud (%.3f%%), "
            "d_token=%d, n_layers=%d, n_heads=%d",
            len(y_train), n_features, n_pos,
            100 * n_pos / len(y_train),
            self.d_token, self.n_layers, self.n_heads,
        )

        # Normalize
        X_train_norm = self._normalize(X_train, fit=True)
        X_val_norm = self._normalize(X_val)

        # Data loaders
        train_loader = self._make_loader(X_train_norm, y_train, batch_size, shuffle=True)
        val_loader = self._make_loader(X_val_norm, y_val, batch_size, shuffle=False)

        # Build model
        self.model = FTTransformerNet(
            n_features=n_features,
            d_token=self.d_token,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info("FTTransformer parameters: %d (%.2fM)", n_params, n_params / 1e6)

        # Loss and optimizer
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=1e-6,
        )

        # Training loop with early stopping
        best_val_pr_auc = -1.0
        best_state = None
        patience_counter = 0

        for epoch in range(1, max_epochs + 1):
            # Train
            self.model.train()
            train_loss = 0.0
            n_batches = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_train_loss = train_loss / max(n_batches, 1)

            # Validate
            self.model.eval()
            all_scores = []
            all_labels = []
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(self.device)
                    logits = self.model(X_batch)
                    scores = torch.sigmoid(logits).cpu().numpy()
                    all_scores.append(scores)
                    all_labels.append(y_batch.numpy())

            y_score = np.concatenate(all_scores)
            y_true = np.concatenate(all_labels)
            val_pr_auc = average_precision_score(y_true, y_score)

            if epoch % 5 == 1 or epoch == max_epochs:
                logger.info(
                    "  Epoch %3d/%d  train_loss=%.4f  val_pr_auc=%.4f  lr=%.2e",
                    epoch, max_epochs, avg_train_loss, val_pr_auc,
                    optimizer.param_groups[0]["lr"],
                )

            # Early stopping
            if val_pr_auc > best_val_pr_auc:
                best_val_pr_auc = val_pr_auc
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(
                        "  Early stopping at epoch %d (best val_pr_auc=%.4f)",
                        epoch, best_val_pr_auc,
                    )
                    break

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        logger.info("FTTransformer training complete. Best val PR-AUC: %.4f", best_val_pr_auc)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probabilities for positive class."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        X_norm = self._normalize(X)
        self.model.eval()

        dataset = TensorDataset(torch.tensor(X_norm, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=512, shuffle=False)

        all_scores = []
        with torch.no_grad():
            for (X_batch,) in loader:
                X_batch = X_batch.to(self.device)
                logits = self.model(X_batch)
                scores = torch.sigmoid(logits).cpu().numpy()
                all_scores.append(scores)

        return np.concatenate(all_scores)

    def save(self, path: str) -> None:
        """Save model weights and normalization stats."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "config": {
                    "n_features": self.model.n_features,
                    "d_token": self.d_token,
                    "n_layers": self.n_layers,
                    "n_heads": self.n_heads,
                    "d_ffn": self.d_ffn,
                    "dropout": self.dropout,
                },
                "feature_mean": self._feature_mean,
                "feature_std": self._feature_std,
            },
            save_path,
        )
        logger.info("Model saved to %s", path)

    def load(self, path: str) -> "FTTransformerFraudModel":
        """Load model weights and normalization stats."""
        data = torch.load(path, map_location=self.device, weights_only=False)
        cfg = data["config"]

        self.model = FTTransformerNet(
            n_features=cfg["n_features"],
            d_token=cfg["d_token"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            d_ffn=cfg["d_ffn"],
            dropout=cfg["dropout"],
        ).to(self.device)
        self.model.load_state_dict(data["model_state"])
        self._feature_mean = data["feature_mean"]
        self._feature_std = data["feature_std"]
        logger.info("Model loaded from %s", path)
        return self
