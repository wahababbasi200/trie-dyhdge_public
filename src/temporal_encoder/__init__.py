"""
src.temporal_encoder
--------------------
Temporal-encoder branch of TriE-DyHDGE: BiLSTM on raw numeric transaction
sequences for account-level fraud detection on PaySim.

This encoder operates on raw (non-tokenized) numeric feature vectors per
account, capturing sequential state transitions and velocity of behavioural
change. It is architecturally parallel to the semantic encoder (which operates
on tokenized sequences) — this parallel dual-input pattern is the thesis's
primary novelty.

Package layout
~~~~~~~~~~~~~~
- ``data``      — load PaySim, filter, build receiver accounts, temporal split,
                  extract ordered numeric feature sequences per account
- ``models``    — BiLSTM encoder, shared MLP classification head
- ``training``  — train loop with early stopping on PR-AUC, multi-seed,
                  evaluate (PR-AUC, ROC-AUC, F1, threshold tuning)
- ``utils``     — config (shared yaml loader)

Entry point
~~~~~~~~~~~
    python -m src.temporal_encoder.training.train
    python -m src.temporal_encoder.training.train --seeds 42 --no-mlflow
"""
