import numpy as np
import pytest

from src.fusion.analyze_results import error_overlap, fusion_scores, load_pair, required_files


def test_download_selection_excludes_training_and_raw_data():
    names = required_files()
    assert len(names) == len(set(names)) == 68
    assert not any("train.npz" in n or n.startswith("dataset/") for n in names)
    assert sum(n.endswith("fusion_model.pt") for n in names) == 15


def test_error_overlap_partition_and_net_change():
    y = np.array([1, 1, 0, 0])
    sem = np.array([0, 1, 1, 0])
    tem = np.array([0, 0, 0, 0])
    fus = np.array([1, 0, 0, 1])
    result = error_overlap(y, sem, tem, fus)
    all_counts = result["all"]
    assert [all_counts[k] for k in ("both_encoders_correct", "semantic_only_wrong", "temporal_only_wrong", "both_encoders_wrong")] == [1, 1, 1, 1]
    assert all_counts["fusion_corrected_temporal"] == 1
    assert all_counts["fusion_introduced_vs_temporal"] == 1
    assert all_counts["fusion_corrected_both"] == 1
    assert result["fraud"]["fusion_errors"] == 1
    assert result["normal"]["fusion_errors"] == 1


def test_load_pair_rejects_misaligned_accounts(tmp_path):
    for view, ids in (("semantic", [1, 2]), ("temporal", [1, 3])):
        folder = tmp_path / f"results/fusion/embeddings/{view}/seed_42"
        folder.mkdir(parents=True)
        np.savez(folder / "val.npz", account_ids=ids, embeddings=np.zeros((2, 128)),
                 labels=[0, 1], probs=[0.2, 0.8])
    with pytest.raises(ValueError, match="alignment"):
        load_pair(tmp_path, 42, "val")


@pytest.mark.parametrize("strategy", ["concat", "gated", "weighted"])
def test_cpu_prediction_uses_saved_scalers_and_checkpoint_architecture(tmp_path, strategy):
    import torch
    from src.fusion.train_fusion import ConcatFusion, GatedFusion, WeightedSumFusion
    torch.manual_seed(9)
    cls = {"concat": ConcatFusion, "gated": GatedFusion, "weighted": WeightedSumFusion}[strategy]
    model = cls(128, [7, 3], 0.3).eval()
    rng = np.random.default_rng(5)
    sem = rng.normal(size=(9, 128)).astype(np.float32)
    tem = rng.normal(size=(9, 128)).astype(np.float32)
    mean, std = np.full(128, 4, dtype=np.float32), np.full(128, 2, dtype=np.float32)
    path = tmp_path / "model.pt"
    torch.save({"strategy": strategy, "state_dict": model.state_dict(),
                "scaler_sem": {"mean": mean, "std": std},
                "scaler_tem": {"mean": -mean, "std": std}}, path)
    with torch.inference_mode():
        expected = torch.sigmoid(model(torch.from_numpy((sem - mean) / std),
                                       torch.from_numpy((tem + mean) / std))).numpy()
    np.testing.assert_allclose(fusion_scores(path, strategy, sem, tem), expected, rtol=1e-6)


def test_notebook_is_valid_and_contains_no_saved_outputs():
    import ast
    import nbformat
    from pathlib import Path
    nb = nbformat.read(Path(__file__).resolve().parents[1] / "notebooks/06_paysim_results_analysis.ipynb", as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None
            assert not cell.outputs


@pytest.mark.parametrize("corrupted", [False, True])
def test_snapshot_reuses_verified_cache_and_rejects_corruption(tmp_path, monkeypatch, corrupted):
    import hashlib
    import json
    import huggingface_hub
    from src.fusion import analyze_results as analysis
    valid = b"saved result"
    (tmp_path / "cached.json").write_bytes(b"changed" if corrupted else valid)
    manifest = {"files": {name: {"size": len(valid), "sha256": hashlib.sha256(valid).hexdigest()}
                          for name in ("cached.json", "missing.json")}}
    downloads = []
    def fake_download(repo, name, **kwargs):
        assert repo == analysis.REPO and kwargs["revision"] == analysis.REVISION
        downloads.append(name)
        path = tmp_path / name
        path.write_bytes(json.dumps(manifest).encode() if name == "state_manifest.json" else valid)
        return str(path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(analysis, "required_files", lambda: ["cached.json", "missing.json"])
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "unused-for-mocked-network")
    if corrupted:
        with pytest.raises(RuntimeError, match="hash mismatch"):
            analysis.prepare_snapshot(tmp_path)
        assert (tmp_path / "cached.json").read_bytes() == b"changed"
        assert not (tmp_path / "analysis_receipt.json").exists()
    else:
        analysis.prepare_snapshot(tmp_path)
        assert "missing.json" in downloads
        assert "cached.json" not in downloads
        assert analysis.read_json(tmp_path / "analysis_receipt.json")["revision"] == analysis.REVISION
