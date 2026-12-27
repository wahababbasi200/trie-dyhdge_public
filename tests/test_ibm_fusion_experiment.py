"""Behavioral checks for the fixed IBM fusion workflow, using tiny fake exports."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

from src.fusion import ibm_experiment as fusion
from src.provenance import atomic_json, sha256


@pytest.fixture
def inputs(tmp_path):
    rng = np.random.default_rng(45)
    scope = 'results/ibm_aml/runs/fixture/clean_v1'
    files = []
    splits = {}
    for split, n in [('train', 80), ('val', 32), ('test', 40)]:
        ids = np.array([f'acct_{i:04d}' for i in range(n)])
        y = np.array(([0, 0, 0, 1] * (n // 4)), dtype=np.int8)
        splits[split] = (ids, y)
        rel = f'data/processed/ibm_aml/{split}_accounts.parquet'
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'is_fraud_receiver': y}, index=ids).to_parquet(path)
        files.append(rel)
    for view in fusion.VIEWS:
        directory = tmp_path / scope / 'fusion/embeddings' / view / 'seed_42'
        directory.mkdir(parents=True)
        prov = {'schema': 1, 'dataset': 'ibm_aml', 'input_fingerprint': 'fixture',
                'export_config': {'seed': 42},
                'models': {'classifier' if view == 'semantic' else 'model': {'weights.pt': 'a' * 64}}}
        atomic_json(directory / 'export_provenance.json', prov)
        atomic_json(directory / 'meta.json', {'seed': 42, 'provenance': prov})
        record = {'dataset': 'ibm_aml', 'input_fingerprint': 'fixture',
                  'training_artifacts': {('classifier/' if view == 'semantic' else '') + 'weights.pt': 'a' * 64},
                  **{k: 0.5 for k in ('val_pr_auc', 'test_pr_auc', 'test_roc_auc', 'test_f1', 'test_precision', 'test_recall')}}
        atomic_json(tmp_path / scope / fusion.SOURCE_RESULTS[view] / 'seed_42/results.json', record)
        files.append(f'{scope}/{fusion.SOURCE_RESULTS[view]}/seed_42/results.json')
        for split, (ids, y) in splits.items():
            X = rng.normal(size=(len(y), 8)).astype(np.float32) + y[:, None]
            X[:, 0] = 7.0 if split == 'train' else 9.0
            np.savez_compressed(directory / f'{split}.npz', embeddings=X, labels=y, account_ids=ids,
                                probs=np.full(len(y), 0.5, dtype=np.float32))
        files += [p.relative_to(tmp_path).as_posix() for p in directory.iterdir()]
    for name in ('XGBoost', 'RandomForest', 'LogisticRegression'):
        rel = f'{scope}/{fusion.SOURCE_RESULTS[name]}/seed_42/results.json'
        atomic_json(tmp_path / rel, record)
        files.append(rel)
    manifest = {'schema': 1, 'dataset': 'ibm_aml', 'input_fingerprint': 'fixture',
                'source_scope': scope, 'revision': 'b' * 40, 'state_repo': 'owner/state',
                'embedding_dim': 8, 'seeds': [42],
                'files': {p: {'sha256': sha256(tmp_path / p), 'size': (tmp_path / p).stat().st_size} for p in files}}
    return tmp_path, manifest


def refresh_entry(root, manifest, rel):
    manifest['files'][rel] = {'sha256': sha256(root / rel), 'size': (root / rel).stat().st_size}


def fast_config():
    return replace(fusion.REFERENCE, hidden_dims=(8,), batch_size=16, max_epochs=2,
                   warmup_steps=0, evals_per_epoch=2, patience_evals=20)


def test_all_views_and_temporal_control_align(inputs):
    root, manifest = inputs
    for views in fusion.COMPARISONS.values():
        data = fusion.load_seed(root, manifest, 42, views)
        assert len(data['train']['X']) == len(views)
        assert len(data['train']['y']) == 80


@pytest.mark.parametrize('change', ['bytes', 'labels', 'model_identity', 'seed'])
def test_corrupt_or_mixed_exports_rejected(inputs, change):
    root, manifest = inputs
    prefix = f'{manifest["source_scope"]}/fusion/embeddings/temporal/seed_42'
    if change in ('bytes', 'labels'):
        rel = prefix + '/val.npz'
        with np.load(root / rel) as data:
            arrays = dict(data)
        arrays['labels'] = arrays['labels'][::-1]
        np.savez_compressed(root / rel, **arrays)
        if change == 'labels':
            refresh_entry(root, manifest, rel)
    else:
        rel = prefix + '/export_provenance.json'
        obj = json.loads((root / rel).read_text())
        if change == 'seed':
            obj['export_config']['seed'] = 123
        else:
            obj['models']['model']['weights.pt'] = 'c' * 64
        atomic_json(root / rel, obj)
        refresh_entry(root, manifest, rel)
        meta_rel = prefix + '/meta.json'
        atomic_json(root / meta_rel, {'seed': 42, 'provenance': obj})
        refresh_entry(root, manifest, meta_rel)
    with pytest.raises(RuntimeError):
        fusion.load_seed(root, manifest, 42, ('temporal',))


def test_checkpoint_scaler_predictions_and_safe_reuse(inputs, monkeypatch):
    root, manifest = inputs
    cfg = fast_config()
    result = fusion.run_comparison(42, 'T', root, manifest, config=cfg, device='cpu')
    directory = fusion.experiment_dir(root, manifest, 'concat_reference_v1') / 'T/seed_42'
    ckpt = torch.load(directory / 'fusion_model.pt', weights_only=False)
    assert ckpt['scalers']['temporal']['mean'][0] == 7
    assert ckpt['scalers']['temporal']['constant'][0]
    assert ckpt['scalers']['temporal']['std'][0] == 1
    assert ckpt['scaler_policy']['fit_split'] == 'train'
    assert result['val_threshold'] == result['test_threshold']
    with np.load(directory / 'predictions_test.npz') as data:
        metrics = fusion.compute_metrics(data['labels'], data['probs'], result['val_threshold'])
        assert result['test_pr_auc'] == metrics['pr_auc']
    monkeypatch.setattr(fusion, 'train_one', lambda *a, **k: pytest.fail('Completed head retrained'))
    assert fusion.run_comparison(42, 'T', root, manifest, config=cfg)['test_pr_auc'] == result['test_pr_auc']
    with pytest.raises(RuntimeError, match='Provenance mismatch'):
        fusion.run_comparison(42, 'T', root, manifest, config=replace(cfg, lr=0.02))
    (directory / 'fusion_model.pt').write_bytes(b'corrupt')
    with pytest.raises(RuntimeError, match='artifact changed'):
        fusion.run_comparison(42, 'T', root, manifest, config=cfg)


def test_incomplete_head_restarts_and_completes(inputs, monkeypatch):
    root, manifest = inputs
    cfg = fast_config()
    original = fusion.train_one
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt('runtime expired')
    monkeypatch.setattr(fusion, 'train_one', interrupted)
    with pytest.raises(KeyboardInterrupt):
        fusion.run_comparison(42, 'STG', root, manifest, config=cfg, device='cpu')
    monkeypatch.setattr(fusion, 'train_one', original)
    result = fusion.run_comparison(42, 'STG', root, manifest, config=cfg, device='cpu')
    assert result['comparison'] == 'STG'


def test_full_summary_requires_every_comparison(inputs):
    root, manifest = inputs
    cfg = fast_config()
    fusion.run_comparison(42, 'T', root, manifest, config=cfg, device='cpu')
    with pytest.raises(RuntimeError, match='incomplete'):
        fusion.summarize(root, manifest, config=cfg)
    for name in ('ST', 'TG', 'SG', 'STG'):
        fusion.run_comparison(42, name, root, manifest, config=cfg, device='cpu')
    output = fusion.summarize(root, manifest, config=cfg)
    summary = json.loads((output / 'summary.json').read_text())
    assert len(summary['models']) == 11
    assert len(summary['paired_differences']) == 8


def test_remote_restore_rejects_wrong_snapshot_before_any_download(inputs, monkeypatch):
    root, manifest = inputs
    remote = root / 'remote_manifest.json'
    atomic_json(remote, {'files': {}})
    calls = []
    def download(*args, **kwargs):
        calls.append(args[1])
        return str(remote)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(hf_hub_download=download))
    with pytest.raises(RuntimeError, match='backup disagrees'):
        fusion.restore_inputs(root, manifest)
    assert calls == ['state_manifest.json']


def test_scope_cannot_escape_workspace(inputs):
    root, manifest = inputs
    with pytest.raises(ValueError):
        fusion.experiment_dir(root, manifest, '../../clean_v1')
    with pytest.raises(ValueError):
        fusion.inside(root, '../outside')
