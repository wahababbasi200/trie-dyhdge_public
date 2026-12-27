"""
datasets.py
-----------
One place that knows where each dataset's inputs live and what shape they are.

Everything downstream — the BiLSTM trainer, the tabular baselines, the semantic
encoder, embedding export — was written when PaySim was the only dataset and
hardcoded its cache path, its 12 feature names, its 34-token vocabulary and its
`token_string` column. Adding IBM-AML meant either threading five parameters
through every entry point or centralising the differences here. This is the
latter.

Nothing about PaySim changes: `get("paysim")` returns exactly the paths and
names those modules already used, so existing results stay reproducible.

Add a dataset by adding a spec, not by editing consumers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import List, Optional
import os
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Processed data is git-ignored, so a git worktree has none. TRIE_DATA_ROOT points it at the
# checkout that has the data (tests/conftest.py sets it); results stay under PROJECT_ROOT.
DATA_ROOT = Path(os.environ.get("TRIE_DATA_ROOT") or PROJECT_ROOT)


@lru_cache(maxsize=None)
def _cached_fingerprint(dataset: str) -> str:
    """input_fingerprint() hashes ~1.5 GiB of caches; once per process is enough."""
    # Published PaySim artifacts predate provenance tracking. Preserve that
    # explicit legacy policy instead of assuming its files cannot be hashed.
    return None if dataset == 'paysim' else _base_get(dataset).input_fingerprint()


def assert_artifact_provenance(results_file, dataset: str, run_name: str) -> dict:
    """Refuse a completed artifact that cannot be shown to match the inputs.

    Every trainer skips a seed whose results.json exists. That is only safe if
    the file says which inputs produced it. Nothing wrote `input_fingerprint`
    before 2026-09-27, so the semantic trainer's guard passed vacuously on
    every earlier run and two input generations coexisted unnoticed -- see
    docs/IBM_AML_ENCODER_PLAN_2026-09-27.md.

    Returns the parsed metrics when the artifact may be reused.
    """
    import json as _json

    current_fingerprint = _cached_fingerprint(dataset)
    metrics = _json.loads(Path(results_file).read_text())
    recorded = metrics.get("input_fingerprint")
    remedy = (f"Delete this seed's artifacts under {Path(results_file).parent} "
              "and retrain, or restore the matching inputs.")
    if recorded is not None and recorded != current_fingerprint:
        raise RuntimeError(
            f"{run_name}: results.json was produced from inputs {recorded}, "
            f"but the current inputs are {current_fingerprint}. " + remedy)
    if recorded is None and current_fingerprint not in (None, "unknown"):
        raise RuntimeError(
            f"{run_name}: results.json records no input fingerprint, so it "
            f"cannot be shown to match the current inputs "
            f"({current_fingerprint}). It predates provenance tracking. " + remedy)
    return metrics

# PaySim's 12-d temporal feature vector, from sequence_builder._extract_raw_features.
PAYSIM_FEATURE_NAMES = [
    "log_amount", "log_old_bal_org", "log_new_bal_org", "log_old_bal_dest",
    "log_new_bal_dest", "balance_delta_org", "balance_delta_dest", "drain_ratio",
    "type_is_transfer", "time_of_day", "day_in_sim", "time_since_prev",
]


@dataclass(frozen=True)
class DatasetSpec:
    """Where a dataset's prepared inputs live and what shape they are."""

    name: str
    temporal_cache: Path          # {split}_sequences.npz + account ids + scaler
    semantic_dir: Path            # {split}_tokenized.parquet + tokenizer config
    token_column: str             # column holding the space-joined tokens
    label_column: str
    max_length: int               # BERT positional budget; >= longest sequence
    results_root: Path
    structural_cache: Optional[Path] = None
    _feature_names: Optional[List[str]] = field(default=None, repr=False)
    _vocab: Optional[List[str]] = field(default=None, repr=False)

    # ── Things read from the prepared cache rather than hardcoded ────────────

    @property
    def feature_names(self) -> List[str]:
        """Temporal feature names. Read from the cache when it publishes them,
        so a change to the builder cannot silently desynchronise the consumers."""
        if self._feature_names is not None:
            return list(self._feature_names)
        published = self.temporal_cache / "feature_names.json"
        if published.is_file():
            return list(json.loads(published.read_text())["feature_names"])
        raise FileNotFoundError(
            f"{self.name}: no feature names for this dataset — expected "
            f"{published} or an explicit list in the spec.")

    @property
    def feature_dim(self) -> int:
        return len(self.feature_names)

    @property
    def vocab(self) -> List[str]:
        """Token vocabulary. IBM-AML publishes its own in tokenizer_config.json;
        PaySim's is a module constant."""
        if self._vocab is not None:
            return list(self._vocab)
        published = self.semantic_dir / "tokenizer_config.json"
        if published.is_file():
            payload = json.loads(published.read_text())
            if "vocab" in payload:
                return list(payload["vocab"])
        raise FileNotFoundError(
            f"{self.name}: no vocabulary found — expected a 'vocab' key in "
            f"{published} or an explicit list in the spec.")

    def input_fingerprint(self) -> str:
        """Short hash identifying the exact inputs a run was trained on.

        Rebuilding the canonical split changes features without changing row
        counts or shapes, so a stale checkpoint looks perfectly valid: the
        trainer skips any seed with a results.json, and MLM resumes any
        checkpoint it finds. Stamping this into results and checkpoints lets
        those paths refuse to reuse artifacts built from different inputs
        instead of silently mixing generations.
        """
        import hashlib

        digest = hashlib.sha256(b'trie-input-manifest-v2\n')
        config = self.temporal_cache.parent / self.name / "split_config.json"
        candidates = [config] if self.name == 'ibm_aml' or config.is_file() else []
        candidates += [self.semantic_dir / "tokenizer_config.json",
                       self.semantic_dir / "segmentation_config.json",
                       self.semantic_dir / "fx_rates.json",
                       self.temporal_cache / "feature_names.json"]
        # The caches themselves, not just the configs describing them. Hashing
        # only the configs cannot prove that the arrays a trainer consumes
        # belong to the expected generation -- a cache could be swapped without
        # moving the fingerprint. Costs a few seconds once per run.
        for split in ("train", "val", "test"):
            candidates += [self.semantic_dir / f"{split}_tokenized.parquet",
                           self.temporal_cache / f"{split}_sequences.npz",
                           self.temporal_cache / f"{split}_account_ids.json"]
            if self.name == 'ibm_aml':
                candidates.append(config.parent / f'{split}_accounts.parquet')
        candidates.append(self.temporal_cache / "scaler.npz")
        if self.structural_cache is not None:
            candidates.append(self.structural_cache / "snapshots.pt")
        used = []
        from src.provenance import sha256
        for path in candidates:
            if path.is_file():
                # Include file names and delimiters; stream each large file.
                digest.update(f'{path.parent.name}/{path.name}\0{sha256(path)}\n'.encode())
                used.append(path.name)
            elif self.name == 'ibm_aml':
                raise FileNotFoundError(f'Required IBM-AML input missing: {path}')
        if not used:
            return "unknown"
        return digest.hexdigest()[:16]

    def tokenized_path(self, split: str) -> Path:
        return self.semantic_dir / f"{split}_tokenized.parquet"

    def sequences_path(self, split: str) -> Path:
        return self.temporal_cache / f"{split}_sequences.npz"


def _paysim() -> DatasetSpec:
    from src.semantic_encoder.data.tokenizer import VOCAB as PAYSIM_VOCAB
    return DatasetSpec(
        name="paysim",
        temporal_cache=DATA_ROOT / "data" / "processed" / "temporal",
        semantic_dir=DATA_ROOT / "data" / "processed" / "preprocessing",
        token_column="token_string",
        label_column="is_fraud_receiver",
        # 34 tokens, 8 per transaction, 30 transactions -> 4 + 8*30 = 244
        max_length=256,
        results_root=PROJECT_ROOT / "results",
        structural_cache=DATA_ROOT / "data" / "processed" / "structural" / "paysim",
        _feature_names=PAYSIM_FEATURE_NAMES,
        _vocab=list(PAYSIM_VOCAB),
    )


def _ibm_aml() -> DatasetSpec:
    return DatasetSpec(
        name="ibm_aml",
        temporal_cache=DATA_ROOT / "data" / "processed" / "ibm_aml_temporal",
        semantic_dir=DATA_ROOT / "data" / "processed" / "ibm_aml_semantic",
        token_column="tokens",
        label_column="is_fraud_receiver",
        # 36 tokens, 9 per transaction, 30 transactions -> 4 + 9*30 = 274.
        # Rounded up to a multiple of 8 for tensor-core friendliness. Measured
        # before choosing: 46.7% of test instances sit at the 30-transaction
        # cap, so truncating to 28 transactions to fit 256 would shorten
        # history for nearly half the evaluation set — the wrong trade against
        # ~15% more attention compute.
        max_length=280,
        results_root=PROJECT_ROOT / "results" / "ibm_aml",
        structural_cache=DATA_ROOT / "data" / "processed" / "structural" / "ibm_aml",
    )


_BUILDERS = {"paysim": _paysim, "ibm_aml": _ibm_aml}


@lru_cache(maxsize=None)
def _base_get(name: str = "paysim") -> DatasetSpec:
    """Resolve a dataset spec by name."""
    if name not in _BUILDERS:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(_BUILDERS)}")
    return _BUILDERS[name]()


def get(name: str = 'paysim') -> DatasetSpec:
    spec = _base_get(name)
    if name == 'paysim':
        return spec
    run_id = os.environ.get('TRIE_RUN_ID', 'clean_v1')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
        raise ValueError('TRIE_RUN_ID must contain only letters, digits, underscores or hyphens')
    return replace(spec, results_root=spec.results_root / 'runs' / _cached_fingerprint(name) / run_id)


def available() -> List[str]:
    return sorted(_BUILDERS)
