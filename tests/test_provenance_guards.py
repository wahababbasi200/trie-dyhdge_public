"""Provenance guards across every trainer and the embedding exporter.

The hole these close: each trainer skips a seed whose results.json exists, and
the exporter reuses an existing .npz, but nothing recorded which inputs
produced them. `input_fingerprint` was unwritten until 2026-09-27, so every
earlier artifact carries None and was reused silently -- which is how two
input generations coexisted unnoticed.
"""

import inspect
import json

import pytest

from src import datasets as registry


def test_fingerprint_covers_the_caches_not_only_the_configs(tmp_path):
    """Hashing only the config files cannot prove the consumed arrays match."""
    src = inspect.getsource(registry.DatasetSpec.input_fingerprint)
    assert "_tokenized.parquet" in src
    assert "_sequences.npz" in src
    assert "snapshots.pt" in src


def _results(tmp_path, fingerprint):
    f = tmp_path / "results.json"
    payload = {"val_pr_auc": 0.1, "test_pr_auc": 0.2}
    if fingerprint is not None:
        payload["input_fingerprint"] = fingerprint
    f.write_text(json.dumps(payload))
    return f


def test_matching_fingerprint_is_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_cached_fingerprint", lambda d: "abc123")
    m = registry.assert_artifact_provenance(_results(tmp_path, "abc123"), "ibm_aml", "run")
    assert m["test_pr_auc"] == 0.2


def test_mismatched_fingerprint_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_cached_fingerprint", lambda d: "abc123")
    with pytest.raises(RuntimeError, match="produced from inputs"):
        registry.assert_artifact_provenance(_results(tmp_path, "OLD"), "ibm_aml", "run")


def test_unrecorded_fingerprint_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_cached_fingerprint", lambda d: "abc123")
    with pytest.raises(RuntimeError, match="records no input fingerprint"):
        registry.assert_artifact_provenance(_results(tmp_path, None), "ibm_aml", "run")


def test_unknown_fingerprint_still_allows_reuse(tmp_path, monkeypatch):
    """PaySim never fingerprints its inputs; forcing a retrain there would be
    a regression, so the check is conditional."""
    monkeypatch.setattr(registry, "_cached_fingerprint", lambda d: "unknown")
    assert registry.assert_artifact_provenance(_results(tmp_path, None), "paysim", "run")


@pytest.mark.parametrize("module_path", [
    "src/temporal_encoder/training/train.py",
    "src/structural_encoder/training/train.py",
    "src/baselines/train.py",
])
def test_every_trainer_checks_provenance_before_skipping(module_path):
    from pathlib import Path
    source = Path(module_path).read_text(encoding="utf-8")
    assert "assert_artifact_provenance" in source, f"{module_path} skips unguarded"
    # and no skip site may still parse results.json directly
    assert "metrics = json.loads(results_file.read_text())" not in source


def test_exporter_records_and_checks_the_generation():
    from pathlib import Path
    source = Path("src/fusion/export_embeddings.py").read_text(encoding="utf-8")
    assert source.count("provenance = _prepare_export(out_dir, spec,") == 3, \
        "all three views must check before reusing an export"
    assert source.count('"input_fingerprint": _cached_fingerprint(spec.name)') == 3, \
        "all three views must record the generation they exported"


def test_existing_exports_are_refused_because_they_predate_the_field(tmp_path, monkeypatch):
    """Every export on disk today has no input_fingerprint in meta.json, so a
    clean run must re-export rather than silently reuse them."""
    from src.fusion import export_embeddings as ex

    monkeypatch.setattr(registry, "_cached_fingerprint", lambda d: "abc123")
    (tmp_path / "meta.json").write_text(json.dumps({"encoder": "bilstm", "seed": 42}))

    class Spec:
        name = "ibm_aml"

    with pytest.raises(RuntimeError, match="Delete that directory and re-export"):
        ex._assert_export_generation(tmp_path, Spec())
