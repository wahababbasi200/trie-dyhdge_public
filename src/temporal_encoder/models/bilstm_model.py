"""
bilstm_model.py
---------------
2-layer Bidirectional LSTM for temporal encoding of raw numeric transaction
sequences. Outputs a 128-d temporal embedding per account.

Architecture:
    Input (batch, seq_len, feature_dim=12)
    -> 2-layer BiLSTM (hidden_size=128 per direction)
    -> Take final hidden states from both directions of the last layer
    -> Concatenate (256-d)
    -> Linear projection -> output_dim (128-d temporal embedding)

The output can be fed to a downstream MLP classifier for standalone
evaluation, or concatenated with the semantic/structural encoder outputs
for multi-view fusion.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

logger = logging.getLogger(__name__)


class BiLSTMEncoder(nn.Module):
    """
    Bidirectional LSTM temporal encoder.

    Parameters
    ----------
    input_dim : int
        Number of features per transaction (default 12).
    hidden_size : int
        LSTM hidden size per direction (default 128).
    num_layers : int
        Number of stacked LSTM layers (default 2).
    output_dim : int
        Dimension of the final temporal embedding (default 128).
    dropout : float
        Dropout between LSTM layers (default 0.2). Not applied to the
        last layer per PyTorch convention.
    """

    def __init__(
        self,
        input_dim: int = 12,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Project concatenated forward+backward final hidden -> output_dim
        self.projection = nn.Linear(hidden_size * 2, output_dim)

        self.config = {
            "input_dim": input_dim,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "output_dim": output_dim,
            "dropout": dropout,
        }

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_dim) — padded sequences
        lengths : (batch,) — actual sequence lengths (before padding)

        Returns
        -------
        embedding : (batch, output_dim) — temporal embedding
        """
        batch_size = x.size(0)

        # Clamp lengths to at least 1 for pack_padded_sequence
        lengths_clamped = lengths.clamp(min=1).cpu()

        # Pack padded sequences for efficient LSTM processing
        packed = pack_padded_sequence(
            x, lengths_clamped, batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, _) = self.lstm(packed)

        # h_n shape: (num_layers * 2, batch, hidden_size)
        # Extract the final layer's forward and backward hidden states
        # Forward final: h_n[-2]  (second to last, since it's [fwd_L0, bwd_L0, fwd_L1, bwd_L1])
        # Backward final: h_n[-1]
        h_forward = h_n[-2]   # (batch, hidden_size)
        h_backward = h_n[-1]  # (batch, hidden_size)

        # Concatenate both directions
        h_cat = torch.cat([h_forward, h_backward], dim=1)  # (batch, hidden_size*2)

        # Project to output dimension
        embedding = self.projection(h_cat)  # (batch, output_dim)

        return embedding


class BiLSTMClassifier(nn.Module):
    """
    Full BiLSTM + MLP classifier for standalone temporal encoder evaluation.

    Combines the BiLSTM encoder with the same MLP classification head
    architecture used by the semantic encoder, ensuring a fair comparison.
    """

    def __init__(
        self,
        input_dim: int = 12,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_dim: int = 128,
        lstm_dropout: float = 0.2,
        mlp_hidden_dims: Tuple[int, ...] = (256, 128),
        mlp_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = BiLSTMEncoder(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            output_dim=output_dim,
            dropout=lstm_dropout,
        )

        # MLP head: matches semantic encoder's FraudMLP architecture
        mlp_layers = []
        dims = [output_dim] + list(mlp_hidden_dims)
        for i in range(len(dims) - 1):
            mlp_layers.append(nn.Linear(dims[i], dims[i + 1]))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(mlp_dropout))
        mlp_layers.append(nn.Linear(dims[-1], 1))
        self.classifier = nn.Sequential(*mlp_layers)

        self.config = {
            **self.encoder.config,
            "mlp_hidden_dims": list(mlp_hidden_dims),
            "mlp_dropout": mlp_dropout,
        }

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns raw logit of shape (batch,). Use sigmoid for probabilities.
        """
        embedding = self.encoder(x, lengths)
        logit = self.classifier(embedding).squeeze(-1)
        return logit

    def get_embedding(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Extract the 128-d temporal embedding (for fusion with other encoders)."""
        return self.encoder(x, lengths)


def save_model(model: BiLSTMClassifier, path: str) -> None:
    """Save model config + state_dict."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": model.config,
    }, path)
    logger.info("BiLSTMClassifier saved -> %s", path)


def load_model(
    path: str,
    device: Optional[torch.device] = None,
) -> BiLSTMClassifier:
    """Load a saved BiLSTMClassifier."""
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = BiLSTMClassifier(
        input_dim=cfg["input_dim"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_dim=cfg["output_dim"],
        lstm_dropout=cfg["dropout"],
        mlp_hidden_dims=cfg["mlp_hidden_dims"],
        mlp_dropout=cfg["mlp_dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    return model
