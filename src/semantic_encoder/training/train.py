"""
train.py
--------

Runs 6 embedding variants × 3 seeds = 18 experiments, logging everything to
MLflow. All hyper-parameters come from experiment_config.yaml via the CFG
singleton.

Usage:
    python -m src.training.train                          # all 18 runs
    python -m src.training.train --variants tfidf word2vec --seeds 42
"""

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

# ── Project root on sys.path ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic_encoder.utils.config import CFG

# MLflow is optional logging, never the only copy of a result (the artifact
# discipline in MASTER_PLAN §7), so importing this module must not require it.
# The temporal trainer already degrades this way; this one used to hard-fail at
# import time, which meant the IBM-AML data path could not even be exercised on
# a machine without mlflow installed.
try:
    from src.semantic_encoder.utils.mlflow_utils import (
        log_artifact_file,
        log_artifacts_dir,
        log_metrics,
        log_params,
        setup_mlflow,
        start_run,
    )
    MLFLOW_AVAILABLE = True
except ImportError as _mlflow_error:  # pragma: no cover - environment dependent
    MLFLOW_AVAILABLE = False
    _MLFLOW_REASON = str(_mlflow_error)

    class _NullRun:
        def __enter__(self): return self
        def __exit__(self, *args): return False

    def _unavailable(*_args, **_kwargs):
        logging.getLogger(__name__).debug(
            "MLflow unavailable (%s); skipping logging call.", _MLFLOW_REASON)

    log_artifact_file = log_artifacts_dir = log_metrics = log_params = _unavailable
    setup_mlflow = _unavailable

    def start_run(*_args, **_kwargs):
        return _NullRun()
from src.semantic_encoder.models.mlp_classifier import FraudMLP, save_mlp, train_mlp
from src.semantic_encoder.models.tfidf_model import TFIDFEmbedder
from src.semantic_encoder.models.word2vec_model import Word2VecEmbedder
from src.semantic_encoder.models.fasttext_model import FastTextEmbedder
from src.semantic_encoder.models.doc2vec_model import Doc2VecEmbedder
from src.semantic_encoder.models.distilbert_model import (
    DistilBERTClassifier,
    DistilBERTEmbedder,
    pretrain_mlm,
    train_distilbert,
)
from src.semantic_encoder.training.evaluate import (
    evaluate_distilbert,
    evaluate_embeddings,
    format_results_table,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
PREPROCESSING_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessing"
ARTIFACTS_PATH = PROJECT_ROOT / "results" / "semantic_encoder" / "model_artifacts"
RESULTS_DIR = PROJECT_ROOT / "results" / "semantic_encoder"
# Set by main() for non-PaySim datasets: the token vocabulary the scratch BERT
# is built over, and the dataset name used to find per-dataset config blocks.
DATASET_VOCAB = None
ACTIVE_DATASET = "paysim"
INPUT_FINGERPRINT = "unknown"
BERT_CLS_CACHE = PROJECT_ROOT / "data" / "processed" / "bert_cls_cache"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ALL_VARIANTS = [
    "tfidf",
    "word2vec",
    "fasttext",
    "doc2vec",
    "distilbert_frozen",
    "distilbert_ft",
    "distilbert_mlm_ft",
    "bert_ft",
    "bert_mlm_ft",
    "bert_scratch",
]
ALL_SEEDS = [42, 123, 456]

# Variants that use the end-to-end transformer training path
E2E_TRANSFORMER_VARIANTS = {
    "distilbert_ft", "distilbert_mlm_ft", "bert_ft", "bert_mlm_ft", "bert_scratch",
}


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data(dataset: str = "paysim") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load tokenised parquets produced by Phase 2–3.

    Returns
    -------
    train_df, val_df, test_df — each with columns:
        token_string        (str, space-separated)
        is_fraud_receiver   (int, 0/1)
        segment             (str)
    """
    from src import datasets as dataset_registry

    spec = dataset_registry.get(dataset)
    logger.info("Loading tokenised splits from %s", spec.semantic_dir)
    frames = []
    for split in ("train", "val", "test"):
        frame = pd.read_parquet(spec.tokenized_path(split))
        # Datasets disagree on the column name: PaySim writes `token_string`,
        # IBM-AML writes `tokens`. Normalise here so nothing downstream cares.
        if spec.token_column != "token_string":
            frame = frame.rename(columns={spec.token_column: "token_string"})
        frames.append(frame)
    train_df, val_df, test_df = frames
    logger.info(
        "Loaded: train=%d  val=%d  test=%d",
        len(train_df), len(val_df), len(test_df),
    )
    return train_df, val_df, test_df


def _subsample_train(train_df: pd.DataFrame, ratio: int, seed: int = 42) -> pd.DataFrame:
    """
    Subsample training data while preserving ALL fraud cases.

    Keeps every fraud row and randomly samples `ratio` × n_fraud non-fraud rows.
    Val and test splits are never touched — evaluation remains unbiased.

    Parameters
    ----------
    ratio : int
        How many non-fraud rows to keep per fraud row (e.g. 15 → 15:1 neg:pos).
    seed  : int
        Random seed for reproducible sampling.
    """
    fraud = train_df[train_df["is_fraud_receiver"] == 1]
    non_fraud = train_df[train_df["is_fraud_receiver"] == 0]
    n_keep = min(len(non_fraud), len(fraud) * ratio)
    non_fraud_sampled = non_fraud.sample(n=n_keep, random_state=seed)
    result = pd.concat([fraud, non_fraud_sampled]).sample(frac=1, random_state=seed).reset_index(drop=True)
    logger.info(
        "Subsampled train: %d → %d  (fraud=%d kept, non-fraud=%d/%d, ratio=1:%d)",
        len(train_df), len(result), len(fraud), n_keep, len(non_fraud), ratio,
    )
    return result


def _get_arrays(
    df: pd.DataFrame,
    need_sequences: bool = True,
) -> Tuple[List[str], Optional[List[List[str]]], np.ndarray]:
    """Extract token_strings, token_sequences, and labels from a split DataFrame.

    `token_sequences` is a list of ~420k Python lists holding ~50M short string
    objects — several GB. Only the bag-of-words variants (tfidf, word2vec,
    doc2vec, fasttext) read it; the transformer paths tokenise the strings
    themselves and discarded it immediately. Building it anyway was most of the
    system-RAM pressure on Colab, where the run sat at 11.3/12.7 GB while the
    GPU used 1.3/15 GB.
    """
    token_strings = df["token_string"].tolist()
    token_sequences = [s.split() for s in token_strings] if need_sequences else None
    labels = df["is_fraud_receiver"].values.astype(np.int32)
    return token_strings, token_sequences, labels


# ─── BERT CLS vector cache (shared across seeds for distilbert_frozen) ────────

def _load_or_compute_cls(
    token_strings: List[str],
    split: str,
    embedder: "DistilBERTEmbedder",
    model_name: str,
    max_length: int,
) -> np.ndarray:
    """
    Load cached 768-dim BERT CLS vectors from disk, or compute + cache them.

    Because the DistilBERT backbone is frozen pretrained weights, its output is
    identical for all seeds. Caching avoids running the slow BERT forward pass
    once per seed — only the cheap apply_projection() call is seed-specific.
    """
    import json

    BERT_CLS_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = BERT_CLS_CACHE / f"{split}_cls768.npy"
    meta_file  = BERT_CLS_CACHE / "cache_meta.json"

    if cache_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if (
            meta.get("model_name") == model_name
            and meta.get("max_length") == max_length
            and meta.get(f"n_{split}") == len(token_strings)
        ):
            logger.info("Loading cached BERT CLS vectors: %s (%d samples)", split, len(token_strings))
            return np.load(cache_file)
        logger.info("Cache mismatch for %s split — recomputing", split)

    logger.info("Computing BERT CLS vectors: %s split (%d samples)…", split, len(token_strings))
    checkpoint_dir = BERT_CLS_CACHE / f"{split}_ckpt"
    cls_vecs = embedder.precompute_cls_vectors(token_strings, checkpoint_path=checkpoint_dir)
    np.save(cache_file, cls_vecs)

    meta: dict = {}
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
    meta.update({"model_name": model_name, "max_length": max_length, f"n_{split}": len(token_strings)})
    meta_file.write_text(json.dumps(meta, indent=2))
    logger.info("Cached BERT CLS vectors → %s", cache_file)
    return cls_vecs


# ─── Artifact helpers ─────────────────────────────────────────────────────────

def resolve_model_config(config_key: str) -> dict:
    """The single place a model's config is resolved.

    Regression guard: this used to happen twice. `_run_transformer_variant`
    merged `models.<key>_<dataset>` over `models.<key>` and used the result for
    MLM pretraining and for final evaluation/export, while `train_distilbert`
    independently read `models.<key>` alone. On IBM-AML that meant MLM and
    evaluation ran at max_length 280 while fine-tuning and checkpoint selection
    ran at 256, with 45.2% of validation and 46.2% of test sequences longer than
    256 tokens. Every phase must resolve through this function.
    """
    resolved = dict(CFG.get("models", {}).get(config_key, {}))
    if DATASET_VOCAB is not None:
        resolved.update(CFG.get("models", {}).get(f"{config_key}_{ACTIVE_DATASET}", {}))
    return resolved


def _artifact_dir(variant: str, seed: int) -> Path:
    d = ARTIFACTS_PATH / variant / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ─── Statistical embedder + MLP path ─────────────────────────────────────────
#  Used by: tfidf, word2vec, fasttext, distilbert_frozen

def _run_statistical(
    variant: str,
    seed: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: torch.device,
) -> Dict:
    """
    Shared training path for all variants that pre-compute embeddings.
    Returns a metrics dict with val_ and test_ prefixed keys.
    """
    np.random.seed(seed)

    train_strings, train_seqs, y_train = _get_arrays(train_df)
    val_strings, val_seqs, y_val = _get_arrays(val_df)
    test_strings, test_seqs, y_test = _get_arrays(test_df)

    adir = _artifact_dir(variant, seed)

    # ── Fit embedder ──────────────────────────────────────────────────────────
    mc = CFG.get("models", {})
    dc = mc.get("distilbert", {})
    if variant == "tfidf":
        tc = mc.get("tfidf", {})
        embedder = TFIDFEmbedder(
            max_features=tc.get("max_features", 5000),
            ngram_range=tuple(tc.get("ngram_range", [1, 3])),
        )
        X_train = embedder.fit_transform(train_strings)
        X_val = embedder.transform(val_strings)
        X_test = embedder.transform(test_strings)
        embedder.save(adir / "embedder.pkl")

    elif variant == "word2vec":
        wc = mc.get("word2vec", {})
        embedder = Word2VecEmbedder(
            vector_size=wc.get("vector_size", 128),
            window=wc.get("window", 5),
            min_count=wc.get("min_count", 1),
            epochs=wc.get("epochs", 20),
            sg=wc.get("sg", 1),
            seed=seed,
        )
        X_train = embedder.fit_transform(train_seqs)
        X_val = embedder.transform(val_seqs)
        X_test = embedder.transform(test_seqs)
        embedder.save(adir / "embedder.model")

    elif variant == "fasttext":
        fc = mc.get("fasttext", {})
        embedder = FastTextEmbedder(
            vector_size=fc.get("vector_size", 128),
            window=fc.get("window", 5),
            min_count=fc.get("min_count", 1),
            epochs=fc.get("epochs", 20),
            seed=seed,
        )
        X_train = embedder.fit_transform(train_seqs)
        X_val = embedder.transform(val_seqs)
        X_test = embedder.transform(test_seqs)
        embedder.save(adir / "embedder.model")

    elif variant == "doc2vec":
        dc2 = mc.get("doc2vec", {})
        embedder = Doc2VecEmbedder(
            vector_size=dc2.get("vector_size", 128),
            window=dc2.get("window", 5),
            min_count=dc2.get("min_count", 1),
            epochs=dc2.get("epochs", 20),
            seed=seed,
        )
        X_train = embedder.fit_transform(train_seqs)   # uses stored doc vectors
        X_val = embedder.transform(val_seqs)           # infers for unseen docs
        X_test = embedder.transform(test_seqs)
        embedder.save(adir / "embedder.model")

    elif variant == "distilbert_frozen":
        model_name = dc.get("model_name", "distilbert-base-uncased")
        cls_dim = dc.get("cls_projection_dim", 128)
        max_length = dc.get("max_length", 128)
        embedder = DistilBERTEmbedder(
            model_name=model_name,
            cls_projection_dim=cls_dim,
            device=device,
            max_length=max_length,
        )
        # BERT backbone is frozen pretrained — CLS vectors are identical for all seeds.
        # Cache to disk so only the first seed pays the inference cost; subsequent
        # seeds skip straight to the cheap apply_projection() linear transform.
        cls_train = _load_or_compute_cls(train_strings, "train", embedder, model_name, max_length)
        cls_val   = _load_or_compute_cls(val_strings,   "val",   embedder, model_name, max_length)
        cls_test  = _load_or_compute_cls(test_strings,  "test",  embedder, model_name, max_length)
        logger.info("Applying seed-%d projection (Linear 768→%d)…", seed, cls_dim)
        X_train = embedder.apply_projection(cls_train)
        X_val   = embedder.apply_projection(cls_val)
        X_test  = embedder.apply_projection(cls_test)
        embedder.save(adir / "embedder")
    else:
        raise ValueError(f"Unknown statistical variant: {variant}")

    input_dim = X_train.shape[1]
    logger.info("Embedding dim: %d", input_dim)

    # ── Train MLP ─────────────────────────────────────────────────────────────
    mlp, history = train_mlp(X_train, y_train, X_val, y_val, input_dim, CFG, seed, device)
    save_mlp(mlp, adir / "mlp.pt")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    val_metrics = evaluate_embeddings(X_val, y_val, mlp, device, split_name="val")
    opt_threshold = val_metrics["val_threshold"]
    test_metrics = evaluate_embeddings(
        X_test, y_test, mlp, device, threshold=opt_threshold, split_name="test"
    )

    all_metrics = {**val_metrics, **test_metrics}
    all_metrics["best_epoch"] = history["best_epoch"]
    all_metrics["best_val_pr_auc"] = history["best_val_pr_auc"]
    return all_metrics


# ─── End-to-end DistilBERT path ───────────────────────────────────────────────
#  Used by: distilbert_ft, distilbert_mlm_ft

def _run_distilbert_e2e(
    variant: str,
    seed: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: torch.device,
) -> Dict:
    """End-to-end fine-tuning path. Returns val_ and test_ prefixed metrics."""
    from transformers import AutoTokenizer

    # Transformer path: the tokeniser consumes the raw strings, so the split
    # word lists are never touched.
    train_strings, _, y_train = _get_arrays(train_df, need_sequences=False)
    val_strings, _, y_val = _get_arrays(val_df, need_sequences=False)
    test_strings, _, y_test = _get_arrays(test_df, need_sequences=False)

    if variant == "bert_scratch":
        config_key = "bert_scratch"
    elif variant.startswith("bert_"):
        config_key = "bert"
    else:
        config_key = "distilbert"
    dc = resolve_model_config(config_key)
    logger.info("Resolved %s config for %s: max_length=%s", config_key,
                ACTIVE_DATASET, dc.get("max_length", 512))
    base_model_name = dc.get("model_name", "distilbert-base-uncased")
    adir = _artifact_dir(variant, seed)

    model_name = base_model_name
    if variant in ("distilbert_mlm_ft", "bert_mlm_ft"):
        mlm_save = adir / "pretrained_mlm"
        logger.info("=== MLM pretraining (seed=%d) ===", seed)
        model_name = pretrain_mlm(
            train_token_strings=train_strings,
            model_name=base_model_name,
            save_path=mlm_save,
            mlm_epochs=dc.get("mlm_epochs", 5),
            mlm_lr=dc.get("mlm_lr", 5e-5),
            mlm_batch_size=dc.get("mlm_batch_size", 32),
            mlm_probability=dc.get("mlm_probability", 0.15),
            max_length=dc.get("max_length", 512),
            seed=seed,
            device=device,
            checkpoint_path=adir / "mlm_ckpt",
        )
    elif variant == "bert_scratch":
        from src.semantic_encoder.models.bert_scratch_model import pretrain_mlm_scratch
        mlm_save = adir / "pretrained_mlm"
        logger.info("=== From-scratch BERT MLM pretraining (seed=%d) ===", seed)
        model_name = pretrain_mlm_scratch(
            train_token_strings=train_strings,
            save_path=mlm_save,
            cfg_scratch=dc,
            seed=seed,
            device=device,
            checkpoint_path=adir / "mlm_ckpt",
            vocab=DATASET_VOCAB,
            input_fingerprint=INPUT_FINGERPRINT,
        )

    logger.info("=== Fine-tuning %s (seed=%d) ===", variant, seed)
    model, history = train_distilbert(
        train_token_strings=train_strings,
        train_labels=y_train,
        val_token_strings=val_strings,
        val_labels=y_val,
        model_name=model_name,
        cfg=CFG,
        seed=seed,
        device=device,
        checkpoint_path=adir / "ft_ckpt",
        config_key=config_key,
        model_cfg=dc,          # resolved once; do not re-resolve downstream
        input_fingerprint=INPUT_FINGERPRINT,
    )
    model.save(adir / "classifier")

    # Evaluate using a DataLoader
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    from src.semantic_encoder.models.distilbert_model import TokenizedDataset, _collate_pad

    max_length = dc.get("max_length", 512)
    pad_id = tokenizer.pad_token_id or 0
    batch_size = CFG.get("models", {}).get("training", {}).get("batch_size", 128)

    def _make_loader(texts, labels):
        ds = TokenizedDataset(texts, labels, tokenizer, max_length)
        return torch.utils.data.DataLoader(
            ds, batch_size=batch_size * 2, shuffle=False, num_workers=0,
            collate_fn=lambda b: _collate_pad(b, pad_id),
        )

    val_loader = _make_loader(val_strings, y_val)
    test_loader = _make_loader(test_strings, y_test)

    val_metrics = evaluate_distilbert(model, val_loader, device, split_name="val")
    opt_threshold = val_metrics["val_threshold"]
    test_metrics = evaluate_distilbert(
        model, test_loader, device, threshold=opt_threshold, split_name="test"
    )

    all_metrics = {**val_metrics, **test_metrics}
    all_metrics["best_epoch"] = history["best_epoch"]
    all_metrics["best_val_pr_auc"] = history["best_val_pr_auc"]
    # Provenance: the effective config, so a results.json can be checked against
    # the run that produced it rather than against today's YAML.
    all_metrics["effective_max_length"] = max_length
    all_metrics["effective_model_config"] = {k: v for k, v in sorted(dc.items())}
    all_metrics["config_key"] = config_key
    return all_metrics


# ─── Single experiment run ────────────────────────────────────────────────────

def run_experiment(
    variant: str,
    seed: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: Optional[torch.device] = None,
) -> Dict:
    """
    Run one (variant, seed) experiment and return the metrics dict.

    Handles MLflow logging, artifact saving, and error isolation.
    Skips the run entirely if results.json already exists in the artifact dir
    (written only after a fully successful run), so restarts never redo
    completed experiments.
    """
    import json

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = f"{variant}_seed{seed}"
    adir = _artifact_dir(variant, seed)
    results_file = adir / "results.json"

    from src.provenance import prepare_run, atomic_json, training_artifacts
    provenance = prepare_run(adir, ACTIVE_DATASET,
                             {'variant': variant, 'seed': seed, 'config': CFG})

    # ── Skip if already completed ─────────────────────────────────────────────
    # ...but only if it was built from the SAME inputs. Rebuilding the canonical
    # split changes features without changing row counts, so a stale
    # results.json is indistinguishable from a current one by inspection.
    if results_file.exists():
        metrics = json.loads(results_file.read_text())
        recorded = metrics.get("input_fingerprint")
        remedy = ("Delete this seed's artifacts (results.json, checkpoints and "
                  "pretrained_mlm) and retrain, or restore the matching inputs.")
        if recorded is not None and recorded != INPUT_FINGERPRINT:
            raise RuntimeError(
                f"{run_name}: results.json was produced from inputs "
                f"{recorded}, but the current inputs are {INPUT_FINGERPRINT}. "
                + remedy)
        # Unrecorded provenance is not proof of a match. Nothing wrote this
        # field until 2026-09-27, so every earlier results.json carries None --
        # and this guard skipped them all silently, which is how two input
        # generations coexisted unnoticed. When the inputs CAN be fingerprinted,
        # an artifact that does not say what it came from must not be reused.
        if recorded is None and INPUT_FINGERPRINT not in (None, "unknown"):
            raise RuntimeError(
                f"{run_name}: results.json records no input fingerprint, so it "
                f"cannot be shown to match the current inputs "
                f"({INPUT_FINGERPRINT}). It predates provenance tracking and is "
                "probably from an older generation. " + remedy)
        logger.info(
            "SKIP   %s  (results.json exists)  val_pr_auc=%.4f  test_pr_auc=%.4f",
            run_name,
            metrics.get("val_pr_auc", float("nan")),
            metrics.get("test_pr_auc", float("nan")),
        )
        return metrics

    logger.info("=" * 60)
    logger.info("START  %s", run_name)
    logger.info("=" * 60)

    # Build params dict for MLflow
    mc = CFG.get("models", {})
    variant_key = "bert_scratch" if variant == "bert_scratch" else variant.split("_")[0]
    params = {
        "variant": variant,
        "seed": seed,
        "device": str(device),
        **{f"model.{k}": v for k, v in mc.get(variant_key, {}).items()},
        **{f"mlp.{k}": v for k, v in mc.get("downstream_mlp", {}).items()},
        **{f"training.{k}": v for k, v in mc.get("training", {}).items()},
    }

    with start_run(run_name, tags={"variant": variant, "seed": str(seed)}):
        log_params(params)

        if variant in E2E_TRANSFORMER_VARIANTS:
            metrics = _run_distilbert_e2e(variant, seed, train_df, val_df, test_df, device)
        else:
            metrics = _run_statistical(variant, seed, train_df, val_df, test_df, device)

        log_metrics(metrics)
        log_artifacts_dir(adir)

    # Provenance. The skip-path guard compares results.json's recorded
    # fingerprint against the current inputs, but nothing ever wrote it, so the
    # guard silently passed on every stale run. Record it here, where both the
    # transformer and statistical paths converge.
    metrics.update(provenance)
    metrics["input_fingerprint"] = INPUT_FINGERPRINT
    metrics["dataset"] = ACTIVE_DATASET

    # Write completion marker — only reached on full success
    if provenance:
        metrics["training_artifacts"] = training_artifacts(adir)
    atomic_json(results_file, metrics)

    logger.info(
        "DONE   %s  val_pr_auc=%.4f  test_pr_auc=%.4f",
        run_name,
        metrics.get("val_pr_auc", float("nan")),
        metrics.get("test_pr_auc", float("nan")),
    )
    return metrics


# ─── Main entrypoint ──────────────────────────────────────────────────────────

def main(
    variants: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    dataset: str = "paysim",
    use_mlflow: bool = True,
    run_tag: Optional[str] = None,
) -> None:
    variants = variants or ALL_VARIANTS
    seeds = seeds or ALL_SEEDS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s  dataset: %s", device, dataset)

    # Non-PaySim datasets bring their own vocabulary, positional budget and
    # results tree; see src/datasets.py.
    global ARTIFACTS_PATH, RESULTS_DIR, DATASET_VOCAB, ACTIVE_DATASET
    global INPUT_FINGERPRINT
    DATASET_VOCAB = None
    INPUT_FINGERPRINT = None
    ACTIVE_DATASET = dataset
    if dataset != 'paysim' and run_tag:
        raise ValueError('Use TRIE_RUN_ID for IBM-AML so all trainers and exporters share one experiment; --run-tag is legacy PaySim only.')
    if dataset != "paysim":
        from src import datasets as dataset_registry
        spec = dataset_registry.get(dataset)
        DATASET_VOCAB = spec.vocab
        ARTIFACTS_PATH = spec.results_root / "semantic_encoder" / "model_artifacts"
        RESULTS_DIR = spec.results_root / "semantic_encoder"
        INPUT_FINGERPRINT = spec.input_fingerprint()
        logger.info("Vocabulary: %d tokens, max_length %d, results -> %s",
                    len(DATASET_VOCAB), spec.max_length, RESULTS_DIR)
        logger.info("Input fingerprint: %s", INPUT_FINGERPRINT)

    # A tagged run writes to its own namespace, so correcting an earlier mistake
    # never overwrites the results that exposed it.
    if run_tag:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_tag):
            raise ValueError(f"--run-tag must be alphanumeric/._-, got {run_tag!r}")
        ARTIFACTS_PATH = ARTIFACTS_PATH.parent / f"model_artifacts__{run_tag}"
        RESULTS_DIR = RESULTS_DIR / f"run__{run_tag}"
        logger.info("Run tag %r -> artifacts %s", run_tag, ARTIFACTS_PATH)

    if use_mlflow and MLFLOW_AVAILABLE:
        mlflow_cfg = CFG.get("mlflow", {})
        setup_mlflow(
            tracking_uri=mlflow_cfg.get("tracking_uri", "file:./mlruns"),
            experiment_name=mlflow_cfg.get("experiment_name",
                                           "fraud-detection-embeddings"),
        )

    train_df, val_df, test_df = load_data(dataset)

    tc = CFG.get("models", {}).get("training", {})
    subsample_ratio = tc.get("subsample_nonfraud_ratio", None)
    if subsample_ratio is not None:
        train_df = _subsample_train(train_df, ratio=int(subsample_ratio), seed=42)

    all_results: Dict[str, Dict] = {}
    failed: List[str] = []

    for variant in variants:
        for seed in seeds:
            run_name = f"{variant}_seed{seed}"
            try:
                metrics = run_experiment(variant, seed, train_df, val_df, test_df, device)
                all_results[run_name] = metrics
            except Exception as exc:
                logger.error("FAILED %s: %s", run_name, exc, exc_info=True)
                failed.append(run_name)

    # Summary
    logger.info("\n%s\n%s\n%s", "=" * 70, format_results_table(all_results), "=" * 70)
    if failed:
        logger.warning("Failed runs: %s", failed)
        raise RuntimeError(f"Training failed for: {', '.join(failed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4: train all embedding variants")
    parser.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--dataset", default="paysim",
                        help="Which prepared dataset to train on (default: paysim)")
    parser.add_argument("--run-tag", default=None,
                        help="suffix the artifact namespace (e.g. --run-tag fixedlen) "
                             "so a rerun cannot overwrite existing results")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="Disable MLflow logging")
    args = parser.parse_args()
    main(args.variants, args.seeds, dataset=args.dataset,
         use_mlflow=not args.no_mlflow, run_tag=args.run_tag)
