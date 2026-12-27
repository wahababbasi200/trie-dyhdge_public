"""Fixed IBM-AML fusion diagnostic over pinned, frozen encoder exports.

Run with ``python -m src.fusion.ibm_experiment --help``. Legacy PaySim trainers
are unchanged. Completed runs require matching inputs, code, config AND outputs.
An interrupted head restarts from its seed; completed heads are never retrained.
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
import torch

from src.fusion.train_fusion import ViewScaler
from src.fusion.train_fusion_v2 import FusionConfig
from src.fusion.train_fusion_v3 import build_model, train_one, _predict
from src.provenance import atomic_json, atomic_npz, atomic_torch_save, bind_directory, json_hash, sha256
from src.semantic_encoder.training.evaluate import compute_metrics

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path('configs/ibm_aml_fusion_inputs.json')
SEEDS = (42, 123, 456, 256, 789)
VIEWS = ('semantic', 'temporal', 'structural')
SPLITS = ('train', 'val', 'test')
COMPARISONS = {
    'T': ('temporal',),
    'ST': ('semantic', 'temporal'),
    'TG': ('temporal', 'structural'),
    'SG': ('semantic', 'structural'),
    'STG': VIEWS,
}
# Fixed before this experiment, not selected on test. Equal search/training
# budgets, not identical parameter counts (input width depends on view count).
REFERENCE = FusionConfig(
    name='concat_reference_v1', hidden_dims=(128,), dropout=0.3,
    lr=3e-4, warmup_steps=100, weight_decay=1e-5, batch_size=512,
    max_epochs=12, pos_weight_mode='full', evals_per_epoch=4,
    smooth_window=1, patience_evals=8,
)
SCALER_POLICY = {'fit_split': 'train', 'threshold': 1e-8,
                 'constant_scale': 1.0, 'constant_action': 'retain_centered',
                 'clip': False}
SOURCE_FILES = (
    'src/fusion/ibm_experiment.py', 'src/fusion/train_fusion.py',
    'src/fusion/train_fusion_v2.py', 'src/fusion/train_fusion_v3.py',
    'src/provenance.py', 'src/semantic_encoder/training/evaluate.py',
)
SOURCE_RESULTS = {
    'semantic': 'semantic_encoder/model_artifacts/bert_scratch',
    'temporal': 'temporal_encoder/model_artifacts',
    'structural': 'structural_encoder/model_artifacts',
    'XGBoost': 'baselines/xgboost/model_artifacts',
    'RandomForest': 'baselines/random_forest/model_artifacts',
    'LogisticRegression': 'baselines/logistic_regression/model_artifacts',
}


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f'Path outside workspace: {relative}')
    return path


def load_manifest(root=ROOT, path=MANIFEST):
    manifest = json.loads((Path(root) / path).read_text(encoding='utf-8'))
    if manifest.get('dataset') != 'ibm_aml' or manifest.get('schema') != 1:
        raise ValueError('Expected IBM-AML fusion input manifest schema 1')
    if not re.fullmatch(r'[0-9a-f]{40}', manifest['revision']):
        raise ValueError('Input backup must be an immutable commit')
    for rel in manifest['files']:
        inside(root, rel)
    return manifest


def check_file(root, relative, entry):
    path = inside(root, relative)
    if not path.is_file() or path.stat().st_size != entry['size'] or sha256(path) != entry['sha256']:
        raise RuntimeError(f'Pinned input mismatch: {relative}; restore the pinned inputs, do not train.')


def restore_inputs(root=ROOT, manifest=None):
    """Download only pinned exports/labels/records, never weights or raw data.

    Refuse conflicting local files. Hub cache downloads resume across attempts;
    atomic copies mean a failed copy cannot publish a partially restored input.
    """
    from huggingface_hub import hf_hub_download
    root = Path(root)
    manifest = manifest or load_manifest(root)
    repo, revision = manifest['state_repo'], manifest['revision']
    remote_path = hf_hub_download(repo, 'state_manifest.json', repo_type='dataset', revision=revision)
    remote = json.loads(Path(remote_path).read_text(encoding='utf-8'))['files']
    for rel, entry in manifest['files'].items():
        if remote.get(rel, {}).get('sha256') != entry['sha256'] or remote.get(rel, {}).get('size') != entry['size']:
            raise RuntimeError(f'Pinned backup disagrees with audited input: {rel}')
    for index, (rel, entry) in enumerate(manifest['files'].items(), 1):
        target = inside(root, rel)
        if target.exists():
            check_file(root, rel, entry)
            continue
        cached = Path(hf_hub_download(repo, rel, repo_type='dataset', revision=revision))
        if cached.stat().st_size != entry['size'] or sha256(cached) != entry['sha256']:
            raise RuntimeError(f'Download checksum mismatch: {rel}')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '.fusion-download.tmp')
        try:
            shutil.copyfile(cached, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'Restored {index}/{len(manifest["files"])}: {rel}', flush=True)
    print(f'PINNED INPUTS RESTORED: {revision}', flush=True)


def seed_paths(manifest, seed, views):
    scope = manifest['source_scope']
    paths = [f'data/processed/ibm_aml/{split}_accounts.parquet' for split in SPLITS]
    for view in views:
        prefix = f'{scope}/fusion/embeddings/{view}/seed_{seed}'
        paths += [f'{prefix}/{name}' for name in ('export_provenance.json', 'meta.json', 'train.npz', 'val.npz', 'test.npz')]
        paths.append(f'{scope}/{SOURCE_RESULTS[view]}/seed_{seed}/results.json')
    return paths


def load_seed(root, manifest, seed, views):
    """Check pinned bytes and actual row/label/feature contracts, including N=1."""
    if seed not in manifest['seeds'] or not views or len(set(views)) != len(views) or any(v not in VIEWS for v in views):
        raise ValueError('Unknown seed or invalid view list')
    for rel in seed_paths(manifest, seed, views):
        check_file(root, rel, manifest['files'][rel])
    data = {s: {'X': []} for s in SPLITS}
    scope = Path(root) / manifest['source_scope']
    for view in views:
        directory = scope / 'fusion/embeddings' / view / f'seed_{seed}'
        prov = json.loads((directory / 'export_provenance.json').read_text())
        meta = json.loads((directory / 'meta.json').read_text())
        record = json.loads((scope / SOURCE_RESULTS[view] / f'seed_{seed}/results.json').read_text())
        if (prov.get('dataset') != 'ibm_aml' or prov.get('input_fingerprint') != manifest['input_fingerprint']
                or prov.get('export_config', {}).get('seed') != seed
                or meta.get('seed') != seed or meta.get('provenance') != prov
                or record.get('input_fingerprint') != manifest['input_fingerprint']
                or record.get('dataset') != 'ibm_aml'):
            raise RuntimeError(f'Export provenance mismatch: {directory}')
        # Validate the recorded encoder model identity without downloading the
        # multi-GB weights. Export files themselves are pinned by SHA-256.
        if not prov.get('models') or not record.get('training_artifacts'):
            raise RuntimeError(f'Missing encoder identity: {directory}')
        for group, hashes in prov['models'].items():
            for name, digest in hashes.items():
                key = f'{"pretrained_mlm" if group == "tokenizer" else group}/{name}' if view == 'semantic' else name
                if record['training_artifacts'].get(key) != digest:
                    raise RuntimeError(f'Encoder record disagrees with export: {directory}/{key}')
        for split in SPLITS:
            with np.load(directory / f'{split}.npz', allow_pickle=False) as exported:
                ids = exported['account_ids'].astype(str)
                labels = exported['labels'].astype(np.float32)
                X = exported['embeddings'].astype(np.float32)
                probs = exported['probs']
            frame = pd.read_parquet(Path(root) / f'data/processed/ibm_aml/{split}_accounts.parquet')
            canonical = frame.index.astype(str).to_numpy()
            order = np.argsort(canonical)
            if (not np.array_equal(ids, canonical[order]) or len(np.unique(ids)) != len(ids)
                    or not np.array_equal(labels, frame.is_fraud_receiver.to_numpy()[order])):
                raise RuntimeError(f'Canonical IDs/labels mismatch: {view}/{seed}/{split}')
            if (X.shape != (len(ids), manifest['embedding_dim']) or not np.isfinite(X).all()
                    or probs.shape != (len(ids),) or not np.isfinite(probs).all()
                    or not ((probs >= 0) & (probs <= 1)).all()
                    or set(np.unique(labels)) != {0, 1}):
                raise RuntimeError(f'Invalid export arrays: {view}/{seed}/{split}')
            data[split]['X'].append(X)
            data[split]['y'], data[split]['account_ids'] = labels, ids
    return data


def verify_inputs(root=ROOT, manifest=None):
    manifest = manifest or load_manifest(root)
    for rel, entry in manifest['files'].items():
        check_file(root, rel, entry)
    for seed in manifest['seeds']:
        data = load_seed(root, manifest, seed, VIEWS)
        print(f'Verified seed {seed}: 9 exports, canonical rows/labels and encoder identities', flush=True)
        del data
    print('INPUT VERIFICATION PASSED', len(manifest['seeds']) * 9, 'exports')


def protocol(manifest, config=REFERENCE):
    return json.loads(json.dumps({
        'schema': 1, 'dataset': 'ibm_aml', 'input_manifest_hash': json_hash(manifest),
        'input_fingerprint': manifest['input_fingerprint'], 'input_revision': manifest['revision'],
        'source_scope': manifest['source_scope'], 'seeds': manifest['seeds'],
        'comparisons': COMPARISONS, 'strategy': 'concat', 'config': asdict(config),
        'scaler_policy': SCALER_POLICY,
        'source_hashes': {rel: sha256(ROOT / rel) for rel in SOURCE_FILES},
        'selection': 'validation AP only; validation F1 threshold reused on test',
        'test_status': 'previously inspected; exploratory, not untouched confirmation',
        'resume': 'skip only hash-verified complete heads; restart incomplete head from its seed',
    }))


def experiment_dir(root, manifest, run_id):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', run_id):
        raise ValueError('run_id must be a simple experiment name')
    return Path(root) / 'results/ibm_aml/fusion_runs' / manifest['input_fingerprint'] / run_id


def prepare_experiment(root, manifest, run_id, config=REFERENCE):
    output = experiment_dir(root, manifest, run_id)
    identity = protocol(manifest, config)
    bind_directory(output, identity, filename='experiment.json')
    return output, identity


def completed_result(directory, identity):
    complete = directory / 'complete.json'
    if not complete.exists():
        return None
    completion = json.loads(complete.read_text())
    expected = {'fusion_model.pt', 'results.json', 'predictions_val.npz', 'predictions_test.npz'}
    if completion.get('identity_hash') != json_hash(identity) or set(completion.get('files', {})) != expected:
        raise RuntimeError(f'Completion identity mismatch: {directory}')
    for rel, digest in completion['files'].items():
        if not (directory / rel).is_file() or sha256(directory / rel) != digest:
            raise RuntimeError(f'Completed artifact changed or missing: {directory / rel}')
    return json.loads((directory / 'results.json').read_text())


def alert_metrics(labels, probs):
    ranked = np.argsort(-probs, kind='stable')
    result = {}
    for k in (100, 500, 1000):
        n = min(k, len(labels))
        hits = int(labels[ranked[:n]].sum())
        result[f'precision_at_{k}'] = hits / n
        result[f'recall_at_{k}'] = hits / int(labels.sum())
        result[f'alerts_at_{k}'] = n
    return result


def run_comparison(seed, comparison, root=ROOT, manifest=None, run_id='concat_reference_v1', config=REFERENCE, device=None):
    manifest = manifest or load_manifest(root)
    output, experiment = prepare_experiment(root, manifest, run_id, config)
    views = COMPARISONS[comparison]
    for rel in seed_paths(manifest, seed, views):
        check_file(root, rel, manifest['files'][rel])
    identity = {'experiment_hash': json_hash(experiment), 'seed': seed, 'comparison': comparison, 'views': list(views)}
    directory = output / comparison / f'seed_{seed}'
    bind_directory(directory, identity)
    previous = completed_result(directory, identity)
    if previous is not None:
        print(f'SKIP verified completed {comparison}/seed_{seed}', flush=True)
        return previous
    data = load_seed(root, manifest, seed, views)
    scalers = [ViewScaler(X) for X in data['train']['X']]
    diagnostics = {}
    for view, scaler, i in zip(views, scalers, range(len(views))):
        diagnostics[view] = {'constant_dimensions': int(scaler.constant.sum()),
                             'max_abs_scaled': {s: float(np.abs(scaler(data[s]['X'][i])).max()) for s in SPLITS}}
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    # An incomplete head is deliberately restarted. The experiment and seed
    # identities are already bound, so overwrite cannot change its protocol.
    metrics = train_one('concat', seed, data, config, device, directory, views=views, overwrite=True)
    checkpoint = torch.load(directory / 'fusion_model.pt', map_location='cpu', weights_only=False)
    for view, scaler in zip(views, scalers):
        saved = checkpoint['scalers'][view]
        if not np.array_equal(saved['mean'], scaler.mean) or not np.array_equal(saved['std'], scaler.std):
            raise RuntimeError('Saved scaler disagrees with training-only fit')
        saved.update({'constant': scaler.constant, 'threshold': scaler.threshold})
    checkpoint['scaler_policy'] = SCALER_POLICY
    checkpoint['identity'] = identity
    model = build_model('concat', manifest['embedding_dim'], len(views), list(config.hidden_dims), config.dropout).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    threshold = metrics['val_threshold']
    for split in ('val', 'test'):
        X = [scalers[i](x) for i, x in enumerate(data[split]['X'])]
        probs = _predict(model, X, device)
        if not np.isfinite(probs).all():
            raise RuntimeError('Nonfinite model probabilities')
        y = data[split]['y'].astype(np.int8)
        recomputed = compute_metrics(y, probs, threshold)
        if abs(recomputed['pr_auc'] - metrics[f'{split}_pr_auc']) > 1e-6:
            raise RuntimeError('Reloaded fusion checkpoint does not reproduce its AP')
        metrics.update({f'{split}_{k}': v for k, v in {**recomputed, **alert_metrics(y, probs)}.items()})
        atomic_npz(directory / f'predictions_{split}.npz', account_ids=data[split]['account_ids'], labels=y, probs=probs)
    metrics.update({'comparison': comparison, 'identity': identity, 'scaler_policy': SCALER_POLICY,
                    'scaler_diagnostics': diagnostics, 'parameter_count': sum(p.numel() for p in model.parameters()),
                    'metric_definition': 'pr_auc is sklearn average_precision_score',
                    'runtime': {'python': sys.version.split()[0], 'torch': torch.__version__,
                                'numpy': np.__version__, 'device': str(device),
                                'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None}})
    atomic_torch_save(checkpoint, directory / 'fusion_model.pt')
    atomic_json(directory / 'results.json', metrics)
    atomic_json(directory / 'complete.json', {'identity_hash': json_hash(identity),
                'files': {rel: sha256(directory / rel) for rel in ('fusion_model.pt', 'results.json', 'predictions_val.npz', 'predictions_test.npz')}})
    print(f'COMPLETE {comparison}/seed_{seed}: validation AP={metrics["val_pr_auc"]:.6f}', flush=True)
    return metrics


def summarize(root=ROOT, manifest=None, run_id='concat_reference_v1', config=REFERENCE):
    manifest = manifest or load_manifest(root)
    output, experiment = prepare_experiment(root, manifest, run_id, config)
    rows, missing = [], []
    for comparison, views in COMPARISONS.items():
        for seed in manifest['seeds']:
            identity = {'experiment_hash': json_hash(experiment), 'seed': seed, 'comparison': comparison, 'views': list(views)}
            metrics = completed_result(output / comparison / f'seed_{seed}', identity)
            if metrics is None:
                missing.append(f'{comparison}/{seed}')
            else:
                rows.append({k: v for k, v in metrics.items() if k.startswith(('val_', 'test_')) and k != 'val_curve'} |
                            {'model': comparison, 'seed': seed, 'parameter_count': metrics['parameter_count']})
    if missing:
        raise RuntimeError(f'Experiment incomplete ({len(missing)} heads): {missing}. Resume training before final summary.')
    for name, rel in SOURCE_RESULTS.items():
        for seed in manifest['seeds']:
            path = f'{manifest["source_scope"]}/{rel}/seed_{seed}/results.json'
            check_file(root, path, manifest['files'][path])
            record = json.loads((Path(root) / path).read_text())
            rows.append({'model': f'original_{name}', 'seed': seed,
                         **{k: record[k] for k in ('val_pr_auc', 'test_pr_auc', 'test_roc_auc', 'test_f1', 'test_precision', 'test_recall')}})
    frame = pd.DataFrame(rows)
    columns = ['val_pr_auc', 'test_pr_auc', 'test_roc_auc', 'test_f1', 'test_precision', 'test_recall', 'test_precision_at_1000', 'test_recall_at_1000']
    table = frame.groupby('model', sort=False)[columns].agg(['mean', 'std'])
    table.columns = ['_'.join(c) for c in table.columns]
    paired = []
    for split in ('val', 'test'):
        values = frame.pivot(index='seed', columns='model', values=f'{split}_pr_auc')
        for control, meaning in [('T', 'joint gain over temporal-only head'), ('ST', 'structural contribution'), ('TG', 'semantic contribution'), ('SG', 'temporal contribution')]:
            delta = values.STG - values[control]
            paired.append({'split': split, 'comparison': f'STG - {control}', 'meaning': meaning,
                           'mean_delta_ap': float(delta.mean()), 'sample_sd_delta_ap': float(delta.std(ddof=1)),
                           'positive_seeds': int((delta > 0).sum()), 'n_seeds': len(delta),
                           'per_seed': {str(k): float(v) for k, v in delta.items()}})
    frame.to_csv(output / 'per_seed_metrics.csv', index=False)
    table.to_csv(output / 'summary.csv')
    atomic_json(output / 'summary.json', {'models': json.loads(table.reset_index().to_json(orient='records')),
                                        'paired_differences': paired,
                                        'note': 'Sample SD across optimization seeds, not independent datasets or a confidence interval. Test results are exploratory.'})
    print(table[['val_pr_auc_mean', 'val_pr_auc_std', 'test_pr_auc_mean', 'test_pr_auc_std']].round(6).to_string())
    print(pd.DataFrame(paired).drop(columns='per_seed').to_string(index=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['restore-inputs', 'verify', 'init', 'train', 'summarize'])
    parser.add_argument('--run-id', default='concat_reference_v1')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=42)
    parser.add_argument('--comparison', choices=COMPARISONS, default='STG')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    manifest = load_manifest()
    if args.action == 'restore-inputs':
        restore_inputs(manifest=manifest)
    elif args.action == 'verify':
        verify_inputs(manifest=manifest)
    elif args.action == 'init':
        output, _ = prepare_experiment(ROOT, manifest, args.run_id)
        print('REGISTERED', output)
    elif args.action == 'train':
        run_comparison(args.seed, args.comparison, manifest=manifest, run_id=args.run_id, device=args.device)
    else:
        summarize(manifest=manifest, run_id=args.run_id)


if __name__ == '__main__':
    main()
