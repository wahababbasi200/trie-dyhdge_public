"""
src.semantic_encoder
--------------------
Semantic-encoder branch of TriE-DyHDGE: tokenization-based fraud detection
on PaySim. Code originated as a standalone MLOps project (now archived at
`archive/fd_project/`) and has been integrated here so the thesis lives in
one tree.

Package layout
~~~~~~~~~~~~~~
- `data`      — load_data, preprocess (account aggregation, temporal split),
                segmentation, tokenizer (34-token domain vocabulary)
- `models`    — TF-IDF, Word2Vec, FastText, Doc2Vec, DistilBERT (frozen / FT /
                MLM+FT), BERT-base (FT / MLM+FT), tiny BERT-from-scratch with
                word-level tokenizer; shared MLP classification head
- `training`  — train (sequential),
                evaluate (PR-AUC, ROC-AUC, F1, threshold tuning)
- `utils`     — config (yaml loader), mlflow_utils (tracking / artifacts)

Entry points
~~~~~~~~~~~~
- Sequential (single machine):   `python -m src.semantic_encoder.training.train`


See `docs/semantic_encoder_implementation.md` for the full implementation
reference and the empirical results.
"""
