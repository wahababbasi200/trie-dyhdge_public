"""
window_eval.py
--------------
Inference-only re-evaluation of the completed IBM-AML clean_v1 models and
concat_reference_v1 fusion heads on a corrected test window (step 1 of
docs/IBM_AML_WINDOW_EVAL.md). Nothing is trained, tuned or selected here.

Every model is first checked against its recorded evaluation on the ORIGINAL
test inputs, and only then scored on the corrected window:

    semantic, temporal   accounts whose inputs are unchanged by the new window
                         must reproduce the exported test probabilities;
    structural           the canonical test snapshot must reproduce the
                         exported test probabilities for every account;
    tabular baselines    the canonical test features must reproduce the
                         recorded test AP;
    fusion heads         the exported test embeddings must reproduce the saved
                         test predictions.

Commands (run from the repository root):
    pin             hash the required local files into the committed pin file
    restore-inputs  download every pinned file from one immutable HF revision
    verify          pinned bytes, input fingerprint and model identities
    init            bind the output scope to this protocol before anything is written
    infer           --model M [--seeds ...]  encoder/baseline inference
    fuse            [--seeds ...]  the 25 existing fusion heads
    summarize       metrics, paired differences, pre-registered predictions
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import atomic_json, atomic_npz, bind_directory, json_hash, sha256

PIN = Path("configs/ibm_aml_window_eval_inputs.json")
WINDOW = "pretail_v1"
FINGERPRINT = "238a4c76fc592a00"
STATE_REPO = "wahababbasi200/trie-dyhdge-state"
SOURCE_SCOPE = f"results/ibm_aml/runs/{FINGERPRINT}/clean_v1"
FUSION_SCOPE = f"results/ibm_aml/fusion_runs/{FINGERPRINT}/concat_reference_v1"
EVAL_INPUTS = f"data/processed/ibm_aml/eval_windows/{WINDOW}"
# Override only for local smoke runs, outside every backed-up directory.
OUTPUT_SCOPE = os.environ.get("TRIE_WINDOW_EVAL_OUTPUT",
                              f"results/ibm_aml/evaluations/{FINGERPRINT}/{WINDOW}")
SEEDS = (42, 123, 456, 256, 789)
ENCODERS = ("semantic", "temporal", "structural")
BASELINES = ("xgboost", "random_forest", "logistic_regression")
MODELS = ENCODERS + BASELINES
COMPARISONS = {"T": ("temporal",), "ST": ("semantic", "temporal"),
               "TG": ("temporal", "structural"), "SG": ("semantic", "structural"),
               "STG": ("semantic", "temporal", "structural")}
ARTIFACTS = {
    "semantic": "semantic_encoder/model_artifacts/bert_scratch",
    "temporal": "temporal_encoder/model_artifacts",
    "structural": "structural_encoder/model_artifacts",
    "xgboost": "baselines/xgboost/model_artifacts",
    "random_forest": "baselines/random_forest/model_artifacts",
    "logistic_regression": "baselines/logistic_regression/model_artifacts",
}
EVAL_FILES = ("test_accounts.parquet", "labels.parquet", "full_window_labels.parquet",
              "test_tokenized.parquet", "test_sequences.npz", "test_account_ids.json",
              "test_snapshot.pt", "build_manifest.json")
# Files hashed into the clean_v1 input fingerprint (src/datasets.py).
CANONICAL_INPUTS = (
    "data/processed/ibm_aml/split_config.json",
    "data/processed/ibm_aml_semantic/tokenizer_config.json",
    "data/processed/ibm_aml_semantic/segmentation_config.json",
    "data/processed/ibm_aml_semantic/fx_rates.json",
    "data/processed/ibm_aml_temporal/feature_names.json",
    *[f"data/processed/ibm_aml_semantic/{s}_tokenized.parquet" for s in ("train", "val", "test")],
    *[f"data/processed/ibm_aml_temporal/{s}_sequences.npz" for s in ("train", "val", "test")],
    *[f"data/processed/ibm_aml_temporal/{s}_account_ids.json" for s in ("train", "val", "test")],
    *[f"data/processed/ibm_aml/{s}_accounts.parquet" for s in ("train", "val", "test")],
    "data/processed/ibm_aml_temporal/scaler.npz",
    "data/processed/structural/ibm_aml/snapshots.pt",
)
SOURCE_FILES = ("src/ibm_aml/window_eval.py", "src/ibm_aml/eval_inputs.py",
                "src/fusion/export_embeddings.py", "src/fusion/train_fusion.py",
                "src/fusion/train_fusion_v3.py", "src/baselines/feature_engineering.py",
                "src/structural_encoder/data/loaders.py", "src/semantic_encoder/training/evaluate.py")
# Reproduction tolerances, fixed before running. Encoder probabilities are
# recomputed on a GPU whose kernels need not match the original bit for bit.
PROB_TOLERANCE = 1e-4
AP_TOLERANCE = 1e-5
ALERT_BUDGETS = (100, 500, 1000)
BATCH_SIZE = 256

# Registered on 2026-10-18 before any corrected-window score existed. The
# summary evaluates each mechanically; all outcomes are reported.
PREDICTIONS = (
    {"id": "P1a", "kind": "structural_positive_median", "threshold": 0.5,
     "statement": "GATv2: the 5-seed mean of the median positive-class probability on the "
                  "corrected window is at least 0.5 (full window 0.012; validation 0.85)."},
    {"id": "P1b", "kind": "structural_ap", "threshold": 0.038,
     "statement": "GATv2: the 5-seed mean AP on the corrected window is at least 0.038, twice "
                  "its 0.0189 AP on the pre-Sept-11 slice of the full window."},
    {"id": "P2", "kind": "stg_minus_st", "threshold": 0.0, "min_positive_seeds": 3,
     "statement": "Fusion: STG minus ST AP on the corrected window has a non-negative 5-seed "
                  "mean and is positive in at least 3 of 5 seeds (full window -0.082, 0/5; "
                  "validation +0.028, 5/5)."},
    {"id": "P3", "kind": "bilstm_halves", "threshold": 0.5,
     "statement": "BiLSTM: the 5-seed mean AP on the corrected window is at most half its "
                  "full-window AP (0.264). Expected from the activity-slice analysis (0.084); "
                  "a consistency check rather than new evidence."},
    {"id": "P4", "kind": "bilstm_xgboost_ratio",
     "statement": "The BiLSTM/XGBoost mean-AP ratio on the corrected window is below the "
                  "full-window ratio (about 1.92)."},
)


# ── Paths and pinned inputs ──────────────────────────────────────────────────

def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Path outside workspace: {relative}")
    return path


def model_dir(model, seed):
    return f"{SOURCE_SCOPE}/{ARTIFACTS[model]}/seed_{seed}"


def export_dir(view, seed):
    return f"{SOURCE_SCOPE}/fusion/embeddings/{view}/seed_{seed}"


def fusion_dir(comparison, seed):
    return f"{FUSION_SCOPE}/{comparison}/seed_{seed}"


def required_files(root=ROOT):
    """Every file the Colab run reads. Model files come from each training record."""
    files = list(CANONICAL_INPUTS)
    for model in MODELS:
        for seed in SEEDS:
            base = model_dir(model, seed)
            record = json.loads(inside(root, f"{base}/results.json").read_text())
            files += [f"{base}/results.json"] + [f"{base}/{rel}" for rel in sorted(record["training_artifacts"])]
    for view in ENCODERS:
        for seed in SEEDS:
            files += [f"{export_dir(view, seed)}/{name}"
                      for name in ("test.npz", "meta.json", "export_provenance.json")]
    files.append(f"{FUSION_SCOPE}/experiment.json")
    for comparison in COMPARISONS:
        for seed in SEEDS:
            files += [f"{fusion_dir(comparison, seed)}/{name}" for name in
                      ("fusion_model.pt", "complete.json", "results.json", "predictions_test.npz")]
    files += [f"{EVAL_INPUTS}/{name}" for name in EVAL_FILES]
    return files


def load_pin(root=ROOT, path=PIN):
    pin = json.loads((Path(root) / path).read_text(encoding="utf-8"))
    if pin.get("schema") != 1 or pin.get("window") != WINDOW or pin.get("input_fingerprint") != FINGERPRINT:
        raise ValueError("Unexpected window-evaluation pin file")
    for rel in pin["files"]:
        inside(root, rel)
    return pin


def check_file(root, relative, entry):
    path = inside(root, relative)
    if not path.is_file() or path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
        raise RuntimeError(f"Pinned input mismatch: {relative}. Restore the pinned inputs; do not evaluate.")


def check_files(root, pin, relatives):
    for rel in relatives:
        check_file(root, rel, pin["files"][rel])


def write_pin(root=ROOT, remote_revision=None):
    """Hash local copies; optionally confirm a remote revision already holds them."""
    files = required_files(root)
    entries = {rel: {"sha256": sha256(inside(root, rel)), "size": inside(root, rel).stat().st_size}
               for rel in files}
    build = json.loads(inside(root, f"{EVAL_INPUTS}/build_manifest.json").read_text())
    for name, entry in build["files"].items():
        if entries[f"{EVAL_INPUTS}/{name}"] != entry:
            raise RuntimeError(f"Built input changed since its manifest: {name}")
    pending = []
    if remote_revision is not None:
        remote = remote_manifest(remote_revision)
        for rel, entry in entries.items():
            found = remote.get(rel)
            if found is None and rel.startswith(EVAL_INPUTS + "/"):
                pending.append(rel)
            elif found is None or found["sha256"] != entry["sha256"] or found["size"] != entry["size"]:
                raise RuntimeError(f"Remote state disagrees with local file: {rel}")
    pin = {"schema": 1, "dataset": "ibm_aml", "window": WINDOW, "input_fingerprint": FINGERPRINT,
           "state_repo": STATE_REPO, "source_scope": SOURCE_SCOPE, "fusion_scope": FUSION_SCOPE,
           "eval_inputs": EVAL_INPUTS, "seeds": list(SEEDS),
           "checked_against_remote": remote_revision,
           "awaiting_upload": pending,
           "files": entries}
    atomic_json(Path(root) / PIN, pin)
    size = sum(e["size"] for e in entries.values())
    print(f"Pinned {len(entries)} files ({size / 1024 ** 3:.3f} GiB) -> {PIN}")
    if pending:
        print(f"{len(pending)} built input files are not on the remote yet; push them with:\n"
              f"  python scripts/sync_hf.py push --repo {STATE_REPO} --only {EVAL_INPUTS}")
    return pin


def remote_manifest(revision):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(STATE_REPO, "state_manifest.json", repo_type="dataset", revision=revision)
    return json.loads(Path(path).read_text(encoding="utf-8"))["files"]


def resolve_revision(revision=""):
    from huggingface_hub import HfApi
    resolved = HfApi().repo_info(STATE_REPO, repo_type="dataset", revision=revision or "main").sha
    if not re.fullmatch(r"[0-9a-f]{40}", resolved):
        raise RuntimeError(f"Could not resolve an immutable state revision: {resolved!r}")
    return resolved


def restore_inputs(root=ROOT, pin=None, revision=""):
    """Download every pinned file from ONE immutable revision, verifying bytes.

    Existing local files are kept only when they match the pin; a mismatching
    local file stops the restore rather than being overwritten.
    """
    from huggingface_hub import hf_hub_download
    root = Path(root)
    pin = pin or load_pin(root)
    resolved = resolve_revision(revision)
    remote = remote_manifest(resolved)
    missing = [rel for rel, entry in pin["files"].items()
               if remote.get(rel, {}).get("sha256") != entry["sha256"]
               or remote.get(rel, {}).get("size") != entry["size"]]
    if missing:
        eval_missing = [rel for rel in missing if rel.startswith(EVAL_INPUTS + "/")]
        hint = (f"\nThe corrected-window inputs are not uploaded yet. On the machine that built "
                f"them run:\n  python scripts/sync_hf.py push --repo {STATE_REPO} --only {EVAL_INPUTS}"
                if eval_missing else "")
        raise RuntimeError(f"Revision {resolved} lacks {len(missing)} pinned files "
                           f"(first: {missing[0]}).{hint}")
    total = len(pin["files"])
    for index, (rel, entry) in enumerate(pin["files"].items(), 1):
        target = inside(root, rel)
        if target.exists():
            check_file(root, rel, entry)
            continue
        cached = Path(hf_hub_download(STATE_REPO, rel, repo_type="dataset", revision=resolved))
        if cached.stat().st_size != entry["size"] or sha256(cached) != entry["sha256"]:
            raise RuntimeError(f"Download checksum mismatch: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".window-eval.tmp")
        try:
            shutil.copyfile(cached, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Restored {index}/{total}: {rel}", flush=True)
    atomic_json(root / ".window_eval_inputs.json",
                {"repo": STATE_REPO, "revision": resolved, "pin_hash": json_hash(pin)})
    print(f"PINNED INPUTS RESTORED: {total} files from {STATE_REPO}@{resolved}", flush=True)
    return resolved


# ── Verification ─────────────────────────────────────────────────────────────

def verify_model(root, model, seed):
    """Recorded fingerprint, dataset and model-file hashes for one checkpoint."""
    base = inside(root, model_dir(model, seed))
    record = json.loads((base / "results.json").read_text())
    if record.get("input_fingerprint") != FINGERPRINT or record.get("dataset") != "ibm_aml":
        raise RuntimeError(f"Training record is not clean_v1 IBM-AML: {base}")
    for rel, digest in record["training_artifacts"].items():
        if sha256(base / rel) != digest:
            raise RuntimeError(f"Model file disagrees with its training record: {base / rel}")
    return record


def verify(root=ROOT, pin=None):
    from src.datasets import _cached_fingerprint
    root = Path(root)
    pin = pin or load_pin(root)
    check_files(root, pin, pin["files"])
    print(f"Pinned bytes verified: {len(pin['files'])} files")
    if _cached_fingerprint("ibm_aml") != FINGERPRINT:
        raise RuntimeError("Canonical inputs do not reproduce the clean_v1 fingerprint")
    print("Input fingerprint reproduced:", FINGERPRINT)
    for model in MODELS:
        for seed in SEEDS:
            verify_model(root, model, seed)
    print(f"Model identities verified: {len(MODELS) * len(SEEDS)} checkpoints")
    build = json.loads(inside(root, f"{EVAL_INPUTS}/build_manifest.json").read_text())
    if build["window"] != WINDOW:
        raise RuntimeError("Built inputs are for a different window")
    for name, entry in build["files"].items():
        check_file(root, f"{EVAL_INPUTS}/{name}", entry)
    for name, rel in (("tokenizer_config", "data/processed/ibm_aml_semantic/tokenizer_config.json"),
                      ("segmentation_config", "data/processed/ibm_aml_semantic/segmentation_config.json"),
                      ("scaler", "data/processed/ibm_aml_temporal/scaler.npz"),
                      ("snapshots", "data/processed/structural/ibm_aml/snapshots.pt"),
                      ("test_tokenized", "data/processed/ibm_aml_semantic/test_tokenized.parquet"),
                      ("test_sequences", "data/processed/ibm_aml_temporal/test_sequences.npz")):
        if build["sources"][name] != pin["files"][rel]["sha256"]:
            raise RuntimeError(f"Corrected-window inputs were built from a different {name}")
    print("Corrected-window inputs match their build manifest and canonical sources")
    for comparison in COMPARISONS:
        for seed in SEEDS:
            directory = inside(root, fusion_dir(comparison, seed))
            completion = json.loads((directory / "complete.json").read_text())
            for name in ("fusion_model.pt", "results.json", "predictions_test.npz"):
                if sha256(directory / name) != completion["files"][name]:
                    raise RuntimeError(f"Fusion artifact disagrees with its completion record: {directory / name}")
    print(f"Fusion heads verified: {len(COMPARISONS) * len(SEEDS)}")
    print("WINDOW EVALUATION INPUTS VERIFIED")


# ── Protocol, outputs and completion ─────────────────────────────────────────

def protocol(root=ROOT, pin=None):
    pin = pin or load_pin(root)
    return json.loads(json.dumps({
        "schema": 1, "dataset": "ibm_aml", "window": WINDOW, "pin_hash": json_hash(pin),
        "input_fingerprint": FINGERPRINT, "seeds": list(SEEDS), "models": list(MODELS),
        "comparisons": COMPARISONS, "prob_tolerance": PROB_TOLERANCE,
        "ap_tolerance": AP_TOLERANCE, "alert_budgets": list(ALERT_BUDGETS),
        "batch_size": BATCH_SIZE, "predictions": PREDICTIONS,
        "source_hashes": {rel: sha256(ROOT / rel) for rel in SOURCE_FILES},
        "selection": "none: inference only with recorded validation thresholds",
        "test_status": "previously inspected test period; exploratory diagnostics",
    }))


def output_root(root=ROOT):
    return Path(root) / OUTPUT_SCOPE


def prepare(root=ROOT, pin=None):
    identity = protocol(root, pin)
    bind_directory(output_root(root), identity, filename="experiment.json")
    return identity


def completed(directory, identity, expected):
    complete = directory / "complete.json"
    if not complete.exists():
        return False
    record = json.loads(complete.read_text())
    if record.get("identity_hash") != json_hash(identity) or set(record.get("files", {})) != set(expected):
        raise RuntimeError(f"Completion identity mismatch: {directory}")
    for name, digest in record["files"].items():
        if not (directory / name).is_file() or sha256(directory / name) != digest:
            raise RuntimeError(f"Completed artifact changed or missing: {directory / name}")
    return True


def finish(directory, identity, names):
    atomic_json(directory / "complete.json", {
        "identity_hash": json_hash(identity),
        "files": {name: sha256(directory / name) for name in names}})


def _labels(root, name):
    frame = pd.read_parquet(inside(root, f"{EVAL_INPUTS}/{name}"))
    frame.index = frame.index.astype(str)
    return frame.sort_index()


def _ordered(account_ids, *arrays):
    ids = np.asarray(account_ids).astype(str)
    order = np.argsort(ids, kind="stable")
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError("Duplicate account ids in predictions")
    return (ids[order],) + tuple(None if a is None else np.asarray(a)[order] for a in arrays)


def _load_export(root, view, seed):
    with np.load(inside(root, f"{export_dir(view, seed)}/test.npz"), allow_pickle=False) as data:
        return {k: data[k] for k in ("account_ids", "embeddings", "probs", "labels")}


def compare_probs(ids, probs, reference_ids, reference_probs, labels=None):
    """Max |difference| on the shared accounts, plus AP on that subset when labelled."""
    from sklearn.metrics import average_precision_score
    reference = pd.Series(np.asarray(reference_probs, dtype=np.float64),
                          index=np.asarray(reference_ids).astype(str))
    ours = pd.Series(np.asarray(probs, dtype=np.float64), index=np.asarray(ids).astype(str))
    shared = ours.index.intersection(reference.index)
    if len(shared) == 0:
        raise RuntimeError("No shared accounts for the reproduction check")
    diff = float(np.abs(ours[shared].to_numpy() - reference[shared].to_numpy()).max())
    result = {"compared": int(len(shared)), "max_abs_prob_diff": diff}
    if labels is not None:
        y = pd.Series(np.asarray(labels), index=np.asarray(ids).astype(str))[shared].to_numpy()
        if 0 < y.sum() < len(y):
            result["ap_ours"] = float(average_precision_score(y, ours[shared]))
            result["ap_reference"] = float(average_precision_score(y, reference[shared]))
    return result


def _require_reproduced(check, what):
    if check["max_abs_prob_diff"] > PROB_TOLERANCE:
        raise RuntimeError(f"{what} did not reproduce its recorded predictions: {check}")
    if "ap_ours" in check and abs(check["ap_ours"] - check["ap_reference"]) > AP_TOLERANCE:
        raise RuntimeError(f"{what} did not reproduce its recorded AP: {check}")


# ── Model inference ──────────────────────────────────────────────────────────

def _semantic(root, seed, record, texts, device):
    import torch
    from transformers import AutoTokenizer
    from src.semantic_encoder.models.distilbert_model import DistilBERTClassifier
    base = inside(root, model_dir("semantic", seed))
    model = DistilBERTClassifier.load(base / "classifier", device=device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(base / "pretrained_mlm")
    max_length = int(record["effective_max_length"])
    embeddings, probs = [], []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            encoded = tokenizer(texts[start:start + BATCH_SIZE], padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt").to(device)
            hidden = model.bert(input_ids=encoded["input_ids"],
                                attention_mask=encoded["attention_mask"]).last_hidden_state[:, 0, :]
            projected = model.projection(hidden)
            embeddings.append(projected.cpu().numpy())
            probs.append(torch.sigmoid(model.mlp_head(projected).squeeze(-1)).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(probs)


def _temporal(root, seed, sequences, lengths, device):
    import torch
    from src.temporal_encoder.models.bilstm_model import load_model
    model = load_model(str(inside(root, f"{model_dir('temporal', seed)}/bilstm_classifier.pt")), device=device)
    model.eval()
    embeddings, probs = [], []
    with torch.no_grad():
        for start in range(0, len(lengths), BATCH_SIZE):
            x = torch.from_numpy(sequences[start:start + BATCH_SIZE]).to(device)
            embedding = model.get_embedding(x, torch.from_numpy(lengths[start:start + BATCH_SIZE]))
            embeddings.append(embedding.cpu().numpy())
            probs.append(torch.sigmoid(model.classifier(embedding).squeeze(-1)).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(probs)


def _structural(root, seed, snapshot, device):
    from src.structural_encoder.data.loaders import EVAL_FANOUT, predict_in_batches
    from src.structural_encoder.models.gat_model import load_model
    model = load_model(str(inside(root, f"{model_dir('structural', seed)}/gat_classifier.pt")),
                       map_location=str(device))
    model.to(device).eval()
    # Same call as the clean_v1 export: exhaustive neighbourhoods, batch 4096.
    probs, embeddings = predict_in_batches(model, snapshot, device, fanout=EVAL_FANOUT,
                                           return_embeddings=True)
    return embeddings, probs


def _baseline(root, model_name, seed):
    base = inside(root, model_dir(model_name, seed))
    if model_name == "xgboost":
        from src.baselines.xgboost_model import XGBoostFraudModel
        return XGBoostFraudModel(seed=seed).load(str(base / "xgboost_model.json"))
    if model_name == "random_forest":
        from src.baselines.random_forest_model import RandomForestFraudModel
        return RandomForestFraudModel().load(str(base / "rf_model.joblib"))
    from src.baselines.logistic_model import LogisticFraudModel
    return LogisticFraudModel().load(str(base / "logistic_model.joblib"))


def infer(model_name, seed, root=ROOT, pin=None, device=None):
    import torch
    root = Path(root)
    pin = pin or load_pin(root)
    experiment = prepare(root, pin)
    identity = {"experiment_hash": json_hash(experiment), "model": model_name, "seed": seed}
    directory = output_root(root) / "models" / model_name / f"seed_{seed}"
    bind_directory(directory, identity)
    names = ["predictions.npz", "reference_check.json"] + (["full_window.npz"] if model_name in BASELINES else [])
    if completed(directory, identity, names):
        print(f"SKIP verified completed {model_name}/seed_{seed}", flush=True)
        return
    base = model_dir(model_name, seed)
    check_files(root, pin, [f"{base}/results.json"]
                + [f"{base}/{rel}" for rel in json.loads(inside(root, f"{base}/results.json").read_text())["training_artifacts"]]
                + [f"{EVAL_INPUTS}/{name}" for name in EVAL_FILES])
    record = verify_model(root, model_name, seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    labels = _labels(root, "labels.parquet")
    window = inside(root, EVAL_INPUTS)
    extra = {}

    if model_name == "semantic":
        frame = pd.read_parquet(window / "test_tokenized.parquet")
        ids = frame["account_id"].astype(str).to_numpy()
        embeddings, probs = _semantic(root, seed, record, frame["tokens"].tolist(), device)
        canonical = pd.read_parquet(inside(root, "data/processed/ibm_aml_semantic/test_tokenized.parquet"))
        unchanged = pd.Series(frame["tokens"].to_numpy(), index=ids).eq(
            pd.Series(canonical["tokens"].to_numpy(), index=canonical["account_id"].astype(str))
            .reindex(ids)).to_numpy()
        exported = _load_export(root, "semantic", seed)
        check = compare_probs(ids[unchanged], probs[unchanged], exported["account_ids"],
                              exported["probs"], labels.loc[ids[unchanged], "is_fraud_receiver"].to_numpy())
        check.update({"basis": "accounts whose token sequence is unchanged by the window",
                      "unchanged": int(unchanged.sum()), "instances": int(len(ids))})
        _require_reproduced(check, f"semantic seed {seed}")
    elif model_name == "temporal":
        with np.load(window / "test_sequences.npz") as data:
            sequences, lengths = data["sequences"], data["lengths"]
        ids = np.asarray(json.loads((window / "test_account_ids.json").read_text())).astype(str)
        embeddings, probs = _temporal(root, seed, sequences, lengths, device)
        with np.load(inside(root, "data/processed/ibm_aml_temporal/test_sequences.npz")) as data:
            canonical_sequences, canonical_lengths = data["sequences"], data["lengths"]
        canonical_ids = json.loads(inside(root, "data/processed/ibm_aml_temporal/test_account_ids.json").read_text())
        position = pd.Series(np.arange(len(canonical_ids)), index=np.asarray(canonical_ids).astype(str))[ids].to_numpy()
        unchanged = ((canonical_lengths[position] == lengths)
                     & (canonical_sequences[position] == sequences).all(axis=(1, 2)))
        exported = _load_export(root, "temporal", seed)
        check = compare_probs(ids[unchanged], probs[unchanged], exported["account_ids"],
                              exported["probs"], labels.loc[ids[unchanged], "is_fraud_receiver"].to_numpy())
        check.update({"basis": "accounts whose sequence is unchanged by the window",
                      "unchanged": int(unchanged.sum()), "instances": int(len(ids))})
        _require_reproduced(check, f"temporal seed {seed}")
    elif model_name == "structural":
        canonical = torch.load(inside(root, "data/processed/structural/ibm_aml/snapshots.pt"),
                               map_location="cpu", weights_only=False)["test"]
        _, reference_probs = _structural(root, seed, canonical, device)
        exported = _load_export(root, "structural", seed)
        check = compare_probs(canonical.labeled_account_ids, reference_probs, exported["account_ids"],
                              exported["probs"], canonical.y.numpy())
        check.update({"basis": "canonical test snapshot, every account"})
        _require_reproduced(check, f"structural seed {seed}")
        del canonical
        snapshot = torch.load(window / "test_snapshot.pt", map_location="cpu", weights_only=False)
        ids = np.asarray(snapshot.labeled_account_ids).astype(str)
        embeddings, probs = _structural(root, seed, snapshot, device)
    else:
        from sklearn.metrics import average_precision_score
        from src.baselines.feature_engineering import _aggregate_sequences
        model = _baseline(root, model_name, seed)
        with np.load(inside(root, "data/processed/ibm_aml_temporal/test_sequences.npz")) as data:
            full_x = _aggregate_sequences(data["sequences"], data["lengths"], "ibm_aml")
            full_y = data["labels"].astype(np.int8)
        full_ids = np.asarray(json.loads(inside(root, "data/processed/ibm_aml_temporal/test_account_ids.json")
                                         .read_text())).astype(str)
        full_probs = model.predict_proba(full_x)
        ap = float(average_precision_score(full_y, full_probs))
        check = {"basis": "canonical test features reproduce the recorded test AP",
                 "ap_ours": ap, "ap_recorded": float(record["test_pr_auc"]),
                 "abs_diff": abs(ap - float(record["test_pr_auc"]))}
        if check["abs_diff"] > AP_TOLERANCE:
            raise RuntimeError(f"{model_name} seed {seed} did not reproduce its recorded AP: {check}")
        ordered = _ordered(full_ids, full_probs, full_y)
        extra["full_window.npz"] = {"account_ids": ordered[0], "probs": ordered[1].astype(np.float32),
                                    "labels": ordered[2]}
        with np.load(window / "test_sequences.npz") as data:
            probs = model.predict_proba(_aggregate_sequences(data["sequences"], data["lengths"], "ibm_aml"))
        ids = np.asarray(json.loads((window / "test_account_ids.json").read_text())).astype(str)
        embeddings = None

    ids, probs, embeddings = _ordered(ids, probs, embeddings)
    if not np.array_equal(ids, labels.index.to_numpy()):
        raise RuntimeError(f"{model_name} seed {seed}: prediction rows do not match the window labels")
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise RuntimeError(f"{model_name} seed {seed}: invalid probabilities")
    arrays = {"account_ids": ids, "probs": probs.astype(np.float32),
              "labels": labels["is_fraud_receiver"].to_numpy(np.int8),
              "involved": labels["is_involved"].to_numpy(np.int8)}
    if embeddings is not None:
        arrays["embeddings"] = embeddings.astype(np.float32)
    atomic_npz(directory / "predictions.npz", **arrays)
    for name, payload in extra.items():
        atomic_npz(directory / name, **payload)
    check.update({"model": model_name, "seed": seed, "device": str(device),
                  "torch": torch.__version__, "completed_at": datetime.now(timezone.utc).isoformat()})
    atomic_json(directory / "reference_check.json", check)
    finish(directory, identity, names)
    print(f"COMPLETE {model_name}/seed_{seed}: reproduction {check.get('max_abs_prob_diff', check.get('abs_diff')):.2e}",
          flush=True)


# ── Fusion heads ─────────────────────────────────────────────────────────────

def apply_saved_scaler(X, saved):
    """Exactly ViewScaler.__call__, from the statistics saved in the checkpoint."""
    scaled = ((X - saved["mean"]) / saved["std"]).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Nonfinite scaled embeddings")
    return scaled


def fusion_probs(checkpoint, views, embeddings, device):
    from src.fusion.train_fusion_v3 import _predict, build_model
    config = checkpoint["config"]
    model = build_model(checkpoint["strategy"], embeddings[0].shape[1], len(views),
                        list(config["hidden_dims"]), config["dropout"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    scaled = [apply_saved_scaler(X, checkpoint["scalers"][view]) for view, X in zip(views, embeddings)]
    return _predict(model, scaled, device)


def fuse(seed, root=ROOT, pin=None, device=None):
    import torch
    root = Path(root)
    pin = pin or load_pin(root)
    experiment = prepare(root, pin)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    window, original = {}, {}
    for view in ENCODERS:
        source = output_root(root) / "models" / view / f"seed_{seed}"
        if not completed(source, {"experiment_hash": json_hash(experiment), "model": view, "seed": seed},
                         ["predictions.npz", "reference_check.json"]):
            raise RuntimeError(f"Run `infer --model {view}` for seed {seed} before fusion")
        with np.load(source / "predictions.npz", allow_pickle=False) as data:
            window[view] = (data["account_ids"], data["embeddings"])
        check_files(root, pin, [f"{export_dir(view, seed)}/test.npz"])
        exported = _load_export(root, view, seed)
        original[view] = (exported["account_ids"].astype(str), exported["embeddings"])
    labels = _labels(root, "labels.parquet")
    for comparison, views in COMPARISONS.items():
        identity = {"experiment_hash": json_hash(experiment), "comparison": comparison, "seed": seed}
        directory = output_root(root) / "fusion" / comparison / f"seed_{seed}"
        bind_directory(directory, identity)
        names = ["predictions.npz", "reference_check.json"]
        if completed(directory, identity, names):
            print(f"SKIP verified completed fusion {comparison}/seed_{seed}", flush=True)
            continue
        source = fusion_dir(comparison, seed)
        check_files(root, pin, [f"{source}/{n}" for n in ("fusion_model.pt", "complete.json",
                                                         "results.json", "predictions_test.npz")])
        checkpoint = torch.load(inside(root, f"{source}/fusion_model.pt"), map_location="cpu", weights_only=False)
        if tuple(checkpoint["views"]) != views or checkpoint["strategy"] != "concat":
            raise RuntimeError(f"Unexpected fusion checkpoint for {comparison}/seed_{seed}")
        # Reproduce the saved test predictions from the original embeddings.
        for view in views[1:]:
            if not np.array_equal(original[view][0], original[views[0]][0]):
                raise RuntimeError("Exported test rows disagree across views")
        reference = fusion_probs(checkpoint, views, [original[v][1] for v in views], device)
        with np.load(inside(root, f"{source}/predictions_test.npz"), allow_pickle=False) as saved:
            check = compare_probs(original[views[0]][0], reference, saved["account_ids"],
                                  saved["probs"], saved["labels"])
        check["basis"] = "original test embeddings reproduce the saved fusion predictions"
        _require_reproduced(check, f"fusion {comparison} seed {seed}")
        ids = window[views[0]][0].astype(str)
        for view in views[1:]:
            if not np.array_equal(window[view][0].astype(str), ids):
                raise RuntimeError("Corrected-window rows disagree across views")
        if not np.array_equal(ids, labels.index.to_numpy()):
            raise RuntimeError("Corrected-window rows do not match the window labels")
        probs = fusion_probs(checkpoint, views, [window[v][1] for v in views], device)
        atomic_npz(directory / "predictions.npz", account_ids=ids, probs=probs.astype(np.float32),
                   labels=labels["is_fraud_receiver"].to_numpy(np.int8),
                   involved=labels["is_involved"].to_numpy(np.int8))
        check.update({"comparison": comparison, "seed": seed, "device": str(device)})
        atomic_json(directory / "reference_check.json", check)
        finish(directory, identity, names)
        print(f"COMPLETE fusion {comparison}/seed_{seed}: reproduction {check['max_abs_prob_diff']:.2e}",
              flush=True)


# ── Summary ──────────────────────────────────────────────────────────────────

def score(labels, involved, probs, threshold):
    """Primary and secondary metrics for one prediction set."""
    from sklearn.metrics import average_precision_score
    from src.semantic_encoder.training.evaluate import compute_metrics
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    metrics = compute_metrics(labels, probs, threshold)
    out = {"ap": metrics["pr_auc"], "roc_auc": metrics["roc_auc"], "f1": metrics["f1"],
           "precision": metrics["precision"], "recall": metrics["recall"],
           "n": int(len(labels)), "positives": int(labels.sum()),
           "ap_involved": float(average_precision_score(np.asarray(involved).astype(int), probs)),
           "median_prob_positive": float(np.median(probs[labels == 1])),
           "median_prob_negative": float(np.median(probs[labels == 0]))}
    ranked = np.argsort(-probs, kind="stable")
    for k in ALERT_BUDGETS:
        hits = int(labels[ranked[:k]].sum())
        out[f"precision_at_{k}"] = hits / min(k, len(labels))
        out[f"recall_at_{k}"] = hits / max(int(labels.sum()), 1)
    return out


def centroid_shift(X, saved):
    """RMS over dimensions of the mean standardised coordinate (train SD units)."""
    z = (np.asarray(X, dtype=np.float64) - saved["mean"]) / saved["std"]
    return float(np.sqrt((z.mean(axis=0) ** 2).mean()))


def evaluate_predictions(per_seed, summary):
    """Mechanical pass/fail for every registered prediction."""
    def mean(model, window, metric):
        return float(np.mean([r[metric] for r in per_seed if r["model"] == model and r["window"] == window]))

    outcome = []
    for prediction in PREDICTIONS:
        kind = prediction["kind"]
        if kind == "structural_positive_median":
            value = mean("structural", "corrected", "median_prob_positive")
            passed = value >= prediction["threshold"]
        elif kind == "structural_ap":
            value = mean("structural", "corrected", "ap")
            passed = value >= prediction["threshold"]
        elif kind == "stg_minus_st":
            deltas = [r["delta_ap"] for r in summary["paired"]
                      if r["window"] == "corrected" and r["comparison"] == "STG - ST"]
            value = {"mean": float(np.mean(deltas)), "positive_seeds": int(sum(d > 0 for d in deltas))}
            passed = value["mean"] >= prediction["threshold"] and value["positive_seeds"] >= prediction["min_positive_seeds"]
        elif kind == "bilstm_halves":
            value = {"corrected": mean("temporal", "corrected", "ap"), "full": mean("temporal", "full", "ap")}
            passed = value["corrected"] <= prediction["threshold"] * value["full"]
        else:
            value = {"corrected": mean("temporal", "corrected", "ap") / mean("xgboost", "corrected", "ap"),
                     "full": mean("temporal", "full", "ap") / mean("xgboost", "full", "ap")}
            passed = value["corrected"] < value["full"]
        outcome.append({**prediction, "value": value, "passed": bool(passed)})
    return outcome


def summarize(root=ROOT, pin=None):
    import torch
    root = Path(root)
    pin = pin or load_pin(root)
    experiment = prepare(root, pin)
    labels = _labels(root, "labels.parquet")
    full_labels = _labels(root, "full_window_labels.parquet")
    rows, missing = [], []

    def add(model, seed, window, ids, probs, threshold, frame):
        aligned = frame.reindex(np.asarray(ids).astype(str))
        if aligned.isna().any().any():
            raise RuntimeError(f"Unlabelled accounts in {model}/{seed}/{window}")
        row = {"model": model, "seed": seed, "window": window,
               **score(aligned["is_fraud_receiver"], aligned["is_involved"], probs, threshold)}
        if window == "full":
            keep = aligned["tail_active"].to_numpy() == 0
            from sklearn.metrics import average_precision_score
            row["ap_pre_sept11_slice"] = float(average_precision_score(
                aligned["is_fraud_receiver"].to_numpy()[keep], np.asarray(probs)[keep]))
        rows.append(row)

    for model in MODELS:
        for seed in SEEDS:
            directory = output_root(root) / "models" / model / f"seed_{seed}"
            identity = {"experiment_hash": json_hash(experiment), "model": model, "seed": seed}
            names = ["predictions.npz", "reference_check.json"] + (["full_window.npz"] if model in BASELINES else [])
            if not completed(directory, identity, names):
                missing.append(f"{model}/{seed}")
                continue
            threshold = json.loads(inside(root, f"{model_dir(model, seed)}/results.json").read_text())["val_threshold"]
            with np.load(directory / "predictions.npz", allow_pickle=False) as data:
                add(model, seed, "corrected", data["account_ids"], data["probs"], threshold, labels)
            full = (_load_export(root, model, seed) if model in ENCODERS
                    else dict(np.load(directory / "full_window.npz", allow_pickle=False)))
            add(model, seed, "full", full["account_ids"], full["probs"], threshold, full_labels)
    for comparison in COMPARISONS:
        for seed in SEEDS:
            directory = output_root(root) / "fusion" / comparison / f"seed_{seed}"
            identity = {"experiment_hash": json_hash(experiment), "comparison": comparison, "seed": seed}
            if not completed(directory, identity, ["predictions.npz", "reference_check.json"]):
                missing.append(f"fusion {comparison}/{seed}")
                continue
            source = fusion_dir(comparison, seed)
            threshold = json.loads(inside(root, f"{source}/results.json").read_text())["val_threshold"]
            with np.load(directory / "predictions.npz", allow_pickle=False) as data:
                add(comparison, seed, "corrected", data["account_ids"], data["probs"], threshold, labels)
            with np.load(inside(root, f"{source}/predictions_test.npz"), allow_pickle=False) as data:
                add(comparison, seed, "full", data["account_ids"], data["probs"], threshold, full_labels)
    if missing:
        raise RuntimeError(f"Evaluation incomplete ({len(missing)}): {missing}")

    frame = pd.DataFrame(rows)
    metrics = [c for c in frame.columns if c not in ("model", "seed", "window")]
    table = frame.groupby(["window", "model"], sort=False)[metrics].agg(["mean", "std"])
    table.columns = ["_".join(c) for c in table.columns]

    paired = []
    for window in ("full", "corrected"):
        values = frame[frame.window == window].pivot(index="seed", columns="model", values="ap")
        for left, right, meaning in (("STG", "ST", "structural contribution"),
                                     ("STG", "TG", "semantic contribution"),
                                     ("STG", "SG", "temporal contribution"),
                                     ("STG", "T", "joint gain over the temporal-only head"),
                                     ("ST", "T", "semantic gain over the temporal-only head"),
                                     ("TG", "T", "structural gain over the temporal-only head")):
            for seed in SEEDS:
                paired.append({"window": window, "comparison": f"{left} - {right}", "meaning": meaning,
                               "seed": seed, "delta_ap": float(values.loc[seed, left] - values.loc[seed, right])})

    shift = []
    for seed in SEEDS:
        checkpoint = torch.load(inside(root, f"{fusion_dir('STG', seed)}/fusion_model.pt"),
                                map_location="cpu", weights_only=False)
        for view in ENCODERS:
            exported = _load_export(root, view, seed)
            keep = full_labels.reindex(exported["account_ids"].astype(str))["tail_active"].to_numpy() == 0
            with np.load(output_root(root) / "models" / view / f"seed_{seed}" / "predictions.npz") as data:
                corrected = data["embeddings"]
            shift.append({"seed": seed, "view": view,
                          "full_window_pre_sept11": centroid_shift(exported["embeddings"][keep],
                                                                   checkpoint["scalers"][view]),
                          "corrected_window": centroid_shift(corrected, checkpoint["scalers"][view])})

    summary = {"paired": paired, "embedding_shift": shift}
    outcome = evaluate_predictions(rows, summary)
    paired_frame = pd.DataFrame(paired)
    paired_table = (paired_frame.groupby(["window", "comparison", "meaning"], sort=False)["delta_ap"]
                    .agg(mean="mean", sd=lambda s: s.std(ddof=1), positive_seeds=lambda s: int((s > 0).sum()))
                    .reset_index())
    shift_table = pd.DataFrame(shift).groupby("view")[["full_window_pre_sept11", "corrected_window"]].mean()

    out = output_root(root)
    frame.to_csv(out / "per_seed_metrics.csv", index=False)
    table.to_csv(out / "summary.csv")
    paired_table.to_csv(out / "paired_differences.csv", index=False)
    atomic_json(out / "summary.json", {
        "models": json.loads(table.reset_index().to_json(orient="records")),
        "paired": json.loads(paired_table.to_json(orient="records")),
        "paired_per_seed": paired, "embedding_shift": shift,
        "embedding_shift_mean": json.loads(shift_table.reset_index().to_json(orient="records")),
        "predictions": outcome,
        "counts": json.loads(inside(root, f"{EVAL_INPUTS}/build_manifest.json").read_text())["counts"],
        "note": ("Inference only; thresholds are the recorded validation thresholds. Sample SD is over "
                 "optimisation seeds, not independent datasets. The test period was inspected before; "
                 "these are exploratory diagnostics.")})
    atomic_json(out / "predictions_check.json", {"predictions": outcome})

    order = list(MODELS) + list(COMPARISONS)
    view = table.reset_index().pivot(index="model", columns="window", values="ap_mean").reindex(order)
    view["corrected_involved"] = table.loc["corrected", "ap_involved_mean"].reindex(order)
    view["full_pre_sept11_slice"] = table.loc["full", "ap_pre_sept11_slice_mean"].reindex(order)
    view["corrected_p@100"] = table.loc["corrected", "precision_at_100_mean"].reindex(order)
    view["corrected_p@1000"] = table.loc["corrected", "precision_at_1000_mean"].reindex(order)
    pd.set_option("display.width", 200)
    print("Mean AP over five seeds (full = canonical test window; corrected = ends 2022-09-10 23:59)")
    print(view[["full", "full_pre_sept11_slice", "corrected", "corrected_involved",
                "corrected_p@100", "corrected_p@1000"]].round(4).to_string())
    print("\nPaired AP differences (mean, sample SD, positive seeds of 5)")
    print(paired_table.round(4).to_string(index=False))
    print("\nEmbedding centroid shift in train-SD units (validation reference: S 0.50, T 0.66, G 0.34)")
    print(shift_table.round(3).to_string())
    print("\nPre-registered predictions")
    for item in outcome:
        print(f"  {item['id']}: {'PASSED' if item['passed'] else 'FAILED'}  value={item['value']}")
    return out


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pin", "restore-inputs", "verify", "init", "infer", "fuse", "summarize"])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--revision", default="", help="state revision; empty resolves main once")
    parser.add_argument("--check-remote", action="store_true", help="pin: confirm the remote main holds the files")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.action == "pin":
        write_pin(remote_revision=resolve_revision() if args.check_remote else None)
    elif args.action == "restore-inputs":
        restore_inputs(revision=args.revision)
    elif args.action == "verify":
        verify()
    elif args.action == "init":
        prepare()
        print("REGISTERED", output_root())
    elif args.action == "infer":
        if args.model is None:
            parser.error("infer needs --model")
        for seed in args.seeds:
            infer(args.model, seed, device=args.device)
    elif args.action == "fuse":
        for seed in args.seeds:
            fuse(seed, device=args.device)
    else:
        summarize()


if __name__ == "__main__":
    main()
