"""
export_embeddings.py
--------------------
Export per-account 128-d embeddings and fraud probabilities from the trained
encoders, in a canonical account_id-sorted order, for fusion training.

Semantic (bert_scratch): loads the fine-tuned classifier
(results/semantic_encoder/model_artifacts/bert_scratch/seed_*/classifier),
runs the BERT backbone over the tokenized parquets, and takes the output of
the projection layer (CLS 128-d -> Linear -> ReLU) as the embedding — the
penultimate representation the MLP head classifies. Probability is
sigmoid(mlp_head(projection)).

Temporal (BiLSTM): loads results/temporal_encoder/model_artifacts/seed_*/
bilstm_classifier.pt, runs get_embedding() over the cached sequence arrays
(data/processed/temporal — canonical split), probability is sigmoid(forward).

Output layout (one npz per encoder/seed/split, rows sorted by account_id):
    results/fusion/embeddings/{encoder}/seed_{seed}/{split}.npz
        account_ids : (n,) unicode
        embeddings  : (n, 128) float32
        probs       : (n,) float32
        labels      : (n,) int8
    results/fusion/embeddings/{encoder}/seed_{seed}/meta.json
        sanity-check PR-AUCs recomputed from the exported probs.

Run `python -m src.fusion.check_alignment` first — this script refuses to
export the temporal encoder if the alignment report is missing or failed.

Usage:
    python -m src.fusion.export_embeddings --encoder semantic
    python -m src.fusion.export_embeddings --encoder temporal
    python -m src.fusion.export_embeddings --encoder semantic --seeds 123 456
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEMANTIC_DATA = PROJECT_ROOT / "data" / "processed" / "preprocessing"
TEMPORAL_DATA = PROJECT_ROOT / "data" / "processed" / "temporal"
SEMANTIC_ARTIFACTS = PROJECT_ROOT / "results" / "semantic_encoder" / "model_artifacts" / "bert_scratch"
TEMPORAL_ARTIFACTS = PROJECT_ROOT / "results" / "temporal_encoder" / "model_artifacts"
STRUCTURAL_ARTIFACTS = PROJECT_ROOT / "results" / "structural_encoder" / "model_artifacts"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "fusion" / "embeddings"
ALIGNMENT_REPORT = PROJECT_ROOT / "results" / "fusion" / "alignment_report.json"

SPLITS = ("train", "val", "test")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
from src.datasets import _cached_fingerprint

logger = logging.getLogger(__name__)


def _paths(dataset: str):
    """Per-dataset input, artifact and output locations.

    Embedding export used to hardcode PaySim everywhere; --dataset reached only
    the structural branch. On an IBM-AML runtime the semantic and temporal
    branches then failed, or -- worse, with PaySim artifacts present -- silently
    exported the wrong dataset into the wrong tree.
    """
    from src import datasets as dataset_registry

    spec = dataset_registry.get(dataset)
    if dataset == "paysim":
        return (spec, SEMANTIC_DATA, TEMPORAL_DATA, SEMANTIC_ARTIFACTS,
                TEMPORAL_ARTIFACTS, OUTPUT_ROOT)
    root = spec.results_root
    return (spec,
            spec.semantic_dir,
            spec.temporal_cache,
            root / "semantic_encoder" / "model_artifacts" / "bert_scratch",
            root / "temporal_encoder" / "model_artifacts",
            root / "fusion" / "embeddings")


def _token_frame(path: Path, spec) -> tuple:
    """Token strings, labels and account ids, however the dataset spells them.

    PaySim writes `token_string` with ids in the index; IBM-AML writes `tokens`
    with an explicit `account_id` column.
    """
    df = pd.read_parquet(path)
    column = spec.token_column if spec.token_column in df.columns else "token_string"
    texts = df[column].tolist()
    labels = df[spec.label_column].to_numpy().astype(np.int8)
    ids = (df["account_id"].astype(str).tolist() if "account_id" in df.columns
           else [str(i) for i in df.index])
    return texts, labels, ids


def _pr_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(labels, probs))


def _save_split(
    out_dir: Path, split: str,
    account_ids: List[str], embeddings: np.ndarray,
    probs: np.ndarray, labels: np.ndarray,
) -> float:
    """Sort rows by account_id, save npz, return PR-AUC of the exported probs."""
    order = np.argsort(np.asarray(account_ids))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream, account_ids=np.asarray(account_ids)[order],
                embeddings=embeddings[order].astype(np.float32),
                probs=probs[order].astype(np.float32),
                labels=labels[order].astype(np.int8),
            )
        temporary.replace(out_dir / f"{split}.npz")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    pr = _pr_auc(labels, probs)
    logger.info("  %s: %d accounts, %d fraud, PR-AUC(exported probs)=%.4f",
                split, len(labels), int(labels.sum()), pr)
    return pr


def _assert_export_generation(out_dir: Path, spec) -> None:
    """Refuse to reuse an export that does not name the generation it came from.

    An export is a function of the model AND its inputs. Nothing recorded which
    inputs produced one, so a mixed-generation restore could silently feed
    fusion embeddings built from one generation alongside labels from another.
    """
    import json as _json

    from src.datasets import _cached_fingerprint

    current = _cached_fingerprint(spec.name)
    meta_file = out_dir / "meta.json"
    recorded = None
    if meta_file.is_file():
        recorded = _json.loads(meta_file.read_text()).get("input_fingerprint")
    if recorded == current:
        return
    raise RuntimeError(
        f"{out_dir} holds an export from inputs {recorded!r}, but the current "
        f"inputs are {current!r}. Delete that directory and re-export.")


def _prepare_export(out_dir, spec, seed_dir, sources, config):
    """Bind exports to validated training provenance AND actual model bytes.

    Written before the first split so a stopped export can resume. A split is
    published atomically by _save_split; meta.json is a report, not a lock.
    """
    from src.datasets import assert_artifact_provenance
    from src.provenance import bind_directory, model_files, sha256
    results_file = Path(seed_dir) / 'results.json'
    if spec.name != 'paysim':
        recorded = assert_artifact_provenance(results_file, spec.name, 'embedding source')
        hashes = recorded.get('training_artifacts', {})
        for source in sources.values():
            source = Path(source)
            files = [source] if source.is_file() else [p for p in source.rglob('*') if p.is_file()]
            for path in files:
                key = path.relative_to(seed_dir).as_posix()
                if hashes.get(key) != sha256(path):
                    raise RuntimeError(f'Model artifact does not match its completed training record: {path}')
    identity = {'schema': 1, 'dataset': spec.name,
                'input_fingerprint': _cached_fingerprint(spec.name),
                'models': {key: model_files(path) for key, path in sources.items()},
                'export_config': config}
    # Existing legacy PaySim exports remain available through the old path.
    # IBM-AML always requires the manifest, including partially completed runs.
    if spec.name != 'paysim':
        bind_directory(out_dir, identity, filename='export_provenance.json')
    return identity


def _cached_pr_auc(path: Path) -> float:
    """Validate a completed split before treating an existing export as reusable."""
    try:
        with np.load(path, allow_pickle=False) as data:
            ids, embeddings = data["account_ids"], data["embeddings"]
            probs, labels = data["probs"], data["labels"]
            n = len(ids)
            valid = (
                n > 0 and ids.shape == (n,) and embeddings.shape == (n, 128)
                and probs.shape == labels.shape == (n,)
                and len(np.unique(ids)) == n and np.array_equal(ids, np.sort(ids))
                and np.isfinite(embeddings).all() and np.isfinite(probs).all()
                and np.isin(labels, [0, 1]).all() and ((probs >= 0) & (probs <= 1)).all()
            )
            if not valid:
                raise ValueError("invalid shapes, IDs, labels, or numeric values")
            return _pr_auc(labels, probs)
    except (OSError, ValueError, KeyError, EOFError) as exc:
        raise RuntimeError(f"Invalid cached export {path}; archive it and re-export this split.") from exc


# ── Semantic (bert_scratch) ──────────────────────────────────────────────────

def export_semantic(seed: int, batch_size: int, device: torch.device,
                    dataset: str = "paysim") -> None:
    from transformers import AutoTokenizer
    from src.semantic_encoder.models.distilbert_model import DistilBERTClassifier
    from src.semantic_encoder.utils.config import CFG

    spec, semantic_data, _, semantic_artifacts, _, out_root = _paths(dataset)
    seed_dir = semantic_artifacts / f"seed_{seed}"
    clf_dir = seed_dir / "classifier"
    if not clf_dir.exists():
        raise FileNotFoundError(f"No classifier for bert_scratch seed {seed}: {clf_dir}")

    logger.info("=== Semantic export: bert_scratch seed %d (%s) ===", seed, device)
    model = DistilBERTClassifier.load(clf_dir, device=device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(seed_dir / "pretrained_mlm")
    # Per-dataset budget: IBM-AML sequences reach 274 tokens against PaySim's 244.
    block = dict(CFG.get("models", {}).get("bert_scratch", {}))
    block.update(CFG.get("models", {}).get(f"bert_scratch_{dataset}", {}))
    if dataset != "paysim":
        from src.datasets import assert_artifact_provenance
        recorded_run = assert_artifact_provenance(seed_dir / "results.json", dataset, "semantic export")
        max_length = recorded_run["effective_max_length"]
    else:
        max_length = block.get("max_length", spec.max_length)

    out_dir = out_root / "semantic" / f"seed_{seed}"
    provenance = _prepare_export(out_dir, spec, seed_dir,
                                 {"classifier": clf_dir, "tokenizer": seed_dir / "pretrained_mlm"},
                                 {"max_length": max_length, "seed": seed})
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"encoder": "bert_scratch", "seed": seed, "max_length": max_length,
            "input_fingerprint": _cached_fingerprint(spec.name)}

    for split in SPLITS:
        out_file = out_dir / f"{split}.npz"
        if out_file.exists():
            meta[f"{split}_pr_auc_exported"] = _cached_pr_auc(out_file)
            logger.info("  %s: already exported — skipping", split)
            continue
        texts, labels, ids = _token_frame(
            semantic_data / f"{split}_tokenized.parquet", spec)

        embs, probs = [], []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt",
                ).to(device)
                out = model.bert(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                )
                cls_hidden = out.last_hidden_state[:, 0, :]
                projected = model.projection(cls_hidden)         # 128-d embedding
                logit = model.mlp_head(projected).squeeze(-1)
                embs.append(projected.cpu().numpy())
                probs.append(torch.sigmoid(logit).cpu().numpy())
                if (i // batch_size) % 100 == 0:
                    logger.info("  %s: %d/%d", split, i, len(texts))

        pr = _save_split(out_dir, split, ids, np.concatenate(embs),
                         np.concatenate(probs), labels)
        meta[f"{split}_pr_auc_exported"] = pr

    # Sanity: compare against the training run's recorded metrics
    results_file = seed_dir / "results.json"
    if results_file.exists():
        recorded = json.loads(results_file.read_text())
        meta["test_pr_auc_recorded"] = recorded.get("test_pr_auc")
        meta["val_threshold_recorded"] = recorded.get("val_threshold")
    from src.provenance import atomic_json
    meta["provenance"] = provenance
    atomic_json(out_dir / "meta.json", meta)
    logger.info("Semantic seed %d done → %s", seed, out_dir)


# ── Temporal (BiLSTM) ────────────────────────────────────────────────────────

def export_temporal(seed: int, batch_size: int, device: torch.device,
                    dataset: str = "paysim") -> None:
    from src.temporal_encoder.models.bilstm_model import load_model

    spec, _, temporal_data, _, temporal_artifacts, out_root = _paths(dataset)
    ckpt = temporal_artifacts / f"seed_{seed}" / "bilstm_classifier.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"No BiLSTM checkpoint for seed {seed}: {ckpt}")

    # Refuse to export from a cache whose split failed (or never passed) the
    # alignment check.
    if dataset == "paysim" and (
            not ALIGNMENT_REPORT.exists()
            or not json.loads(ALIGNMENT_REPORT.read_text()).get("all_passed")):
        raise RuntimeError(
            "Alignment report missing or failed — run "
            "`python -m src.fusion.check_alignment` (and fix any failure) first."
        )

    logger.info("=== Temporal export: BiLSTM seed %d (%s) ===", seed, device)
    model = load_model(str(ckpt), device=device)
    model.eval()

    out_dir = out_root / "temporal" / f"seed_{seed}"
    provenance = _prepare_export(out_dir, spec, ckpt.parent, {"model": ckpt}, {"seed": seed})
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"encoder": "bilstm", "seed": seed,
            "input_fingerprint": _cached_fingerprint(spec.name)}

    for split in SPLITS:
        out_file = out_dir / f"{split}.npz"
        if out_file.exists():
            meta[f"{split}_pr_auc_exported"] = _cached_pr_auc(out_file)
            logger.info("  %s: already exported — skipping", split)
            continue
        npz = np.load(temporal_data / f"{split}_sequences.npz")
        with open(temporal_data / f"{split}_account_ids.json") as f:
            ids = json.load(f)
        sequences, lengths, labels = npz["sequences"], npz["lengths"], npz["labels"]

        embs, probs = [], []
        with torch.no_grad():
            for i in range(0, len(ids), batch_size):
                x = torch.from_numpy(sequences[i:i + batch_size]).to(device)
                l = torch.from_numpy(lengths[i:i + batch_size])
                emb = model.get_embedding(x, l)
                logit = model.classifier(emb).squeeze(-1)
                embs.append(emb.cpu().numpy())
                probs.append(torch.sigmoid(logit).cpu().numpy())

        pr = _save_split(out_dir, split, ids, np.concatenate(embs),
                         np.concatenate(probs), labels.astype(np.int8))
        meta[f"{split}_pr_auc_exported"] = pr

    results_file = temporal_artifacts / f"seed_{seed}" / "results.json"
    if results_file.exists():
        recorded = json.loads(results_file.read_text())
        meta["test_pr_auc_recorded"] = recorded.get("test_pr_auc")
        meta["val_threshold_recorded"] = recorded.get("val_threshold")
    from src.provenance import atomic_json
    meta["provenance"] = provenance
    atomic_json(out_dir / "meta.json", meta)
    logger.info("Temporal seed %d done → %s", seed, out_dir)


def export_structural(seed: int, device: torch.device, dataset: str = "paysim") -> None:
    """GAT structural embeddings for the labeled (receiver, in-split) accounts.

    Uses the same time-bounded snapshots the encoder trained on, so the
    information-availability semantics match the other views. Rows are the
    canonical split accounts, sorted by account_id like every other export.
    """
    from src.structural_encoder.models.gat_model import load_model as load_gat
    from src.structural_encoder.training.train import prepare_snapshots

    from src import datasets as dataset_registry

    spec = dataset_registry.get(dataset)
    out_root = (OUTPUT_ROOT if dataset == "paysim"
                else spec.results_root / "fusion" / "embeddings")

    structural_artifacts = (STRUCTURAL_ARTIFACTS / dataset if dataset == "paysim"
                            else spec.results_root / "structural_encoder"
                            / "model_artifacts")
    ckpt = structural_artifacts / f"seed_{seed}" / "gat_classifier.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"No GAT checkpoint for seed {seed}: {ckpt}")

    logger.info("=== Structural export: GAT %s seed %d (%s) ===", dataset, seed, device)
    model = load_gat(str(ckpt), map_location=str(device))
    model.to(device).eval()
    snapshots = prepare_snapshots(dataset)

    out_dir = out_root / "structural" / f"seed_{seed}"
    provenance = _prepare_export(out_dir, spec, ckpt.parent, {"model": ckpt},
                                 {"seed": seed, "eval_fanout": [-1, -1]})
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"encoder": "gat", "seed": seed, "dataset": dataset,
            "input_fingerprint": _cached_fingerprint(spec.name)}

    for split in SPLITS:
        out_file = out_dir / f"{split}.npz"
        if out_file.exists():
            meta[f"{split}_pr_auc_exported"] = _cached_pr_auc(out_file)
            logger.info("  %s: already exported — skipping", split)
            continue
        snap = snapshots[split]
        # Batched by default: a full-graph forward over the IBM-AML test
        # snapshot needs ~9.7 GiB for one attention intermediate. The loader
        # walks labelled nodes in canonical order, so rows stay aligned with
        # labeled_account_ids.
        from src.structural_encoder.data.loaders import (
            EVAL_FANOUT, predict_in_batches, should_sample)

        if should_sample(snap):
            # Exhaustive neighbourhoods: exported embeddings must reproduce the
            # recorded evaluation, and sampled inference is not deterministic.
            probs, emb = predict_in_batches(model, snap, device,
                                            fanout=EVAL_FANOUT,
                                            return_embeddings=True)
        else:
            with torch.no_grad():
                hidden = model.encoder(snap.x.to(device), snap.edge_index.to(device),
                                       snap.edge_attr.to(device))
                hidden = hidden[snap.labeled_index.to(device)]
                probs = torch.sigmoid(model.head(hidden).squeeze(-1)).cpu().numpy()
                emb = hidden.cpu().numpy()
        pr = _save_split(out_dir, split, list(snap.labeled_account_ids),
                         emb, probs, snap.y.numpy().astype(np.int8))
        meta[f"{split}_pr_auc_exported"] = pr

    results_file = structural_artifacts / f"seed_{seed}" / "results.json"
    if results_file.exists():
        recorded = json.loads(results_file.read_text())
        meta["test_pr_auc_recorded"] = recorded.get("test_pr_auc")
        meta["val_threshold_recorded"] = recorded.get("val_threshold")
    from src.provenance import atomic_json
    meta["provenance"] = provenance
    atomic_json(out_dir / "meta.json", meta)
    logger.info("Structural seed %d done → %s", seed, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True,
                        choices=["semantic", "temporal", "structural"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Default: every seed with a saved model")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dataset", default="paysim",
                        help="Which dataset's encoders to export (structural).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.encoder == "semantic":
        seeds = args.seeds or sorted(
            int(p.name.split("_")[1]) for p in _paths(args.dataset)[3].glob("seed_*")
            if (p / "classifier").exists()
        )
        if not seeds:
            raise RuntimeError("No completed semantic classifiers found for export.")
        for seed in seeds:
            export_semantic(seed, args.batch_size, device, args.dataset)
    elif args.encoder == "structural":
        seeds = args.seeds or sorted(
            int(p.name.split("_")[1])
            for p in ((STRUCTURAL_ARTIFACTS / args.dataset) if args.dataset == "paysim"
                      else _paths(args.dataset)[0].results_root / "structural_encoder"
                      / "model_artifacts").glob("seed_*")
            if (p / "gat_classifier.pt").exists()
        )
        if not seeds:
            raise RuntimeError(
                f"No completed GAT checkpoints for '{args.dataset}' to export.")
        for seed in seeds:
            export_structural(seed, device, dataset=args.dataset)
    else:
        seeds = args.seeds or sorted(
            int(p.name.split("_")[1]) for p in _paths(args.dataset)[4].glob("seed_*")
            if (p / "bilstm_classifier.pt").exists()
        )
        if not seeds:
            raise RuntimeError("No completed temporal checkpoints found for export.")
        for seed in seeds:
            export_temporal(seed, args.batch_size, device, args.dataset)


if __name__ == "__main__":
    main()
