"""
fusion
------
Multi-view fusion of the TriE-DyHDGE encoders.

- `check_alignment`   — verify semantic and temporal pipelines agree on the
                        account universe and labels of every split (run first).
- `export_embeddings` — dump per-account 128-d embeddings + fraud
                        probabilities from the trained semantic (bert_scratch)
                        and temporal (BiLSTM) encoders, in a canonical
                        account_id-sorted order, ready for fusion training.

Usage:
    python -m src.fusion.check_alignment
    python -m src.fusion.export_embeddings --encoder temporal
    python -m src.fusion.export_embeddings --encoder semantic
"""
