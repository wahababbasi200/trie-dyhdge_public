"""Read-only input/alignment checks, plus an optional CUDA sampler smoke test."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(expected, exports=False, seeds=(42,), gpu_smoke=False):
    import numpy as np
    import pandas as pd
    import torch
    from src.datasets import get
    from src.provenance import sha256
    spec = get('ibm_aml')
    fingerprint = spec.input_fingerprint()
    if fingerprint != expected:
        raise RuntimeError(f'Input fingerprint {fingerprint}, expected {expected}')
    config = json.loads((ROOT / 'data/processed/ibm_aml/split_config.json').read_text())
    snapshots = torch.load(spec.structural_cache / 'snapshots.pt', map_location='cpu', weights_only=False)
    for split in ('train', 'val', 'test'):
        path = ROOT / f'data/processed/ibm_aml/{split}_accounts.parquet'
        assert sha256(path) == config['splits'][split]['file_sha256']
        canonical = pd.read_parquet(path)
        ids = canonical.index.astype(str).to_numpy()
        labels = canonical.is_fraud_receiver.to_numpy()
        tokenized = pd.read_parquet(spec.tokenized_path(split))
        assert np.array_equal(ids, tokenized.account_id.astype(str))
        assert np.array_equal(labels, tokenized.is_fraud_receiver)
        assert int(tokenized.tokens.str.split().str.len().max()) <= spec.max_length
        assert list(ids) == json.loads((spec.temporal_cache / f'{split}_account_ids.json').read_text())
        with np.load(spec.sequences_path(split)) as sequences:
            assert np.array_equal(labels, sequences['labels'])
            assert np.isfinite(sequences['sequences']).all()
        snap = snapshots[split]
        assert torch.isfinite(snap.x).all() and torch.isfinite(snap.edge_attr).all()
        assert np.array_equal(ids, snap.labeled_account_ids)
        assert np.array_equal(labels, snap.y.numpy())
        assert np.array_equal(snap.node_ids[snap.labeled_index.numpy()], ids)
        print(f'{split}: {len(ids):,} accounts, {labels.sum():,} positives; all three inputs aligned')
        if exports:
            order = np.argsort(ids)
            for seed in seeds:
                for view in ('semantic', 'temporal', 'structural'):
                    directory = spec.results_root / f'fusion/embeddings/{view}/seed_{seed}'
                    provenance = json.loads((directory / 'export_provenance.json').read_text())
                    assert provenance['input_fingerprint'] == fingerprint
                    with np.load(directory / f'{split}.npz') as data:
                        assert np.array_equal(data['account_ids'], ids[order])
                        assert np.array_equal(data['labels'], labels[order])
                        assert data['embeddings'].shape == (len(ids), 128)
                        assert np.isfinite(data['embeddings']).all()
                        assert np.isfinite(data['probs']).all()
                        assert ((data['probs'] >= 0) & (data['probs'] <= 1)).all()
    if gpu_smoke:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; select a GPU runtime before training')
        from src.structural_encoder.data.loaders import make_loader
        from torch_geometric.nn import GATv2Conv
        # Exercise the compiled neighbor sampler, edge features, CUDA forward
        # and backward. This is functionality evidence, not a full-run VRAM bound.
        batch = next(iter(make_loader(snapshots['train'], batch_size=16, fanout=[25, 10])))
        batch = batch.to('cuda')
        model = GATv2Conv(batch.x.shape[1], 8, heads=2,
                          edge_dim=batch.edge_attr.shape[1]).cuda()
        model(batch.x, batch.edge_index, batch.edge_attr).square().mean().backward()
        torch.cuda.synchronize()
        print('CUDA neighbor sampling/attention backward passed:', torch.cuda.get_device_name())
    print('INPUTS VERIFIED', fingerprint)
    print('RUN ROOT', spec.results_root)
    if exports:
        print('EXPORTS VERIFIED', len(seeds) * 9, 'files')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expected', required=True)
    p.add_argument('--exports', action='store_true')
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--gpu-smoke', action='store_true')
    args = p.parse_args()
    check(args.expected, args.exports, args.seeds, args.gpu_smoke)
