"""Run and checkpoint identities. Never infer provenance from output existence."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from functools import lru_cache


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


@lru_cache(maxsize=1)
def implementation_hash():
    root = Path(__file__).resolve().parent
    return json_hash({p.relative_to(root).as_posix(): hashlib.sha256(
        p.read_text(encoding='utf-8').encode()).hexdigest() for p in sorted(root.rglob('*.py'))})


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, default=str)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def bind_directory(directory, identity, *, filename='provenance.json'):
    """An existing directory must have the same declared identity, even mid-run."""
    directory = Path(directory)
    path = directory / filename
    if path.exists():
        recorded = json.loads(path.read_text(encoding='utf-8'))
        if recorded != identity:
            raise RuntimeError(f'Provenance mismatch at {path}; use a new experiment name.')
    else:
        if directory.exists() and any(directory.iterdir()):
            raise RuntimeError(f'Unrecorded provenance at {directory}; archive it or use a new experiment name.')
        atomic_json(path, identity)
    return identity


def prepare_run(directory, dataset, config):
    """Capture inputs/config before training; legacy PaySim retains its old behavior."""
    if dataset == 'paysim':
        return {}
    from src.datasets import _cached_fingerprint
    identity = {'schema': 1, 'dataset': dataset,
                'input_fingerprint': _cached_fingerprint(dataset),
                'config_hash': json_hash(config), 'effective_config': config,
                'implementation_hash': implementation_hash()}
    # Normalize tuples and paths exactly as they will be serialized.
    identity = json.loads(json.dumps(identity, default=str))
    return bind_directory(directory, identity)


def checkpoint_identity(directory, fingerprint, config, model_source=None):
    if fingerprint is None:
        return
    identity = {'input_fingerprint': fingerprint, 'config_hash': json_hash(config)}
    if model_source is not None:
        identity['model_source'] = model_files(model_source)
    bind_directory(directory, identity)


def model_files(path):
    """Hash a checkpoint file or an explicitly scoped model/tokenizer directory."""
    path = Path(path)
    if path.is_file():
        return {path.name: sha256(path)}
    files = sorted(p for p in path.rglob('*') if p.is_file())
    if not files:
        raise FileNotFoundError(f'No model files at {path}')
    return {p.relative_to(path).as_posix(): sha256(p) for p in files}


def training_artifacts(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): sha256(p)
            for p in sorted(directory.rglob('*'))
            if p.is_file() and p.suffix in ('.pt', '.safetensors', '.joblib', '.bin', '.json')
            and p.name not in ('results.json', 'provenance.json', 'progress.json')
            and not any(part.endswith('_ckpt') for part in p.relative_to(directory).parts)}


def atomic_torch_save(state, path):
    import torch
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(state, stream)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
