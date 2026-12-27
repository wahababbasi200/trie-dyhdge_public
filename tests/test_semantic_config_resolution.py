"""Stage 1 regression: one resolved sequence limit across every phase.

The bug this pins: `_run_transformer_variant` merged `models.<key>_<dataset>`
over `models.<key>` and used the result for MLM pretraining and for final
evaluation/export, while `train_distilbert` independently read `models.<key>`
alone. On IBM-AML that ran MLM and evaluation at max_length 280 but fine-tuning
and checkpoint selection at 256, with 45.2% of validation and 46.2% of test
sequences longer than 256 tokens. Checkpoints were therefore selected on
truncated inputs and reported on untruncated ones.
"""

import inspect

import pytest

from src.semantic_encoder.models import distilbert_model
from src.semantic_encoder.training import train as train_mod
from src.semantic_encoder.utils.config import CFG


def test_config_declares_the_override_this_guards():
    models = CFG.get("models", {})
    assert models["bert_scratch"]["max_length"] == 256
    assert models["bert_scratch_ibm_aml"]["max_length"] == 280


@pytest.fixture
def ibm_aml(monkeypatch):
    """Resolve as an IBM-AML run without touching the real dataset registry."""
    monkeypatch.setattr(train_mod, "ACTIVE_DATASET", "ibm_aml")
    monkeypatch.setattr(train_mod, "DATASET_VOCAB", {"[PAD]": 0})


def test_resolver_applies_the_per_dataset_override(ibm_aml):
    assert train_mod.resolve_model_config("bert_scratch")["max_length"] == 280


def test_resolver_leaves_paysim_alone(monkeypatch):
    monkeypatch.setattr(train_mod, "ACTIVE_DATASET", "paysim")
    monkeypatch.setattr(train_mod, "DATASET_VOCAB", None)
    assert train_mod.resolve_model_config("bert_scratch")["max_length"] == 256


def test_override_does_not_discard_the_rest_of_the_block(ibm_aml):
    """The override is a merge, not a replacement: architecture keys survive."""
    resolved = train_mod.resolve_model_config("bert_scratch")
    base = CFG["models"]["bert_scratch"]
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads"):
        assert resolved[key] == base[key]


def test_fine_tuning_accepts_a_resolved_config():
    """Without this parameter, fine-tuning re-resolves and loses the override."""
    params = inspect.signature(distilbert_model.train_distilbert).parameters
    assert "model_cfg" in params
    assert params["model_cfg"].default is None


def test_fine_tuning_prefers_the_resolved_config_over_a_fresh_lookup():
    source = inspect.getsource(distilbert_model.train_distilbert)
    assert 'models_c.get(config_key, {}) if model_cfg is None else model_cfg' in source, \
        "train_distilbert must prefer the caller's resolved config"


def test_the_caller_passes_the_resolved_config_through():
    source = inspect.getsource(train_mod._run_distilbert_e2e)
    assert "dc = resolve_model_config(config_key)" in source
    assert "model_cfg=dc" in source, "fine-tuning must receive the resolved config"


def test_every_phase_reads_the_same_resolved_object(ibm_aml):
    """MLM, fine-tuning and evaluation must all take max_length from `dc`.

    Checked structurally: the function resolves once and never re-reads a model
    config section afterwards.
    """
    source = inspect.getsource(train_mod._run_distilbert_e2e)
    assert source.count("resolve_model_config(") == 1
    assert 'CFG.get("models", {}).get(config_key' not in source, \
        "a second resolution reintroduces the split-config bug"
    assert source.count('dc.get("max_length"') >= 1
    assert "cfg_scratch=dc" in source, "MLM pretraining must use the resolved config"


def test_results_record_the_effective_configuration():
    """A results.json must be checkable against the run that produced it."""
    source = inspect.getsource(train_mod._run_distilbert_e2e)
    for key in ("effective_max_length", "effective_model_config", "config_key"):
        assert key in source


def test_run_tag_namespaces_artifacts(monkeypatch, tmp_path):
    """A corrected rerun must not overwrite the results that exposed the bug."""
    source = inspect.getsource(train_mod.main)
    assert "model_artifacts__" in source and "run__" in source
    assert 're.fullmatch(r"[A-Za-z0-9_-]+", run_tag)' in source, \
        "a run tag becomes a path component and must be validated"


def test_results_record_the_input_fingerprint():
    """The skip-path guard compares a recorded fingerprint against the current
    inputs. Nothing wrote it, so every existing IBM-AML results.json has
    input_fingerprint=None and the guard passed vacuously."""
    source = inspect.getsource(train_mod.run_experiment)
    assert 'metrics["input_fingerprint"] = INPUT_FINGERPRINT' in source
    assert 'metrics["dataset"] = ACTIVE_DATASET' in source
    # and it must be set before the completion marker is written
    assert source.index('metrics["input_fingerprint"]') < source.index("atomic_json(results_file")


def _capture_finetune_max_length(model_cfg):
    """Run train_distilbert far enough to see what length it tokenises at."""
    from unittest import mock
    import numpy as np
    import torch
    import torch.nn as nn

    captured = {}

    class Stop(Exception):
        pass

    class FakeTok:
        pad_token_id, vocab_size, model_max_length = 0, 37, 512

    class FakeModel(nn.Module):
        def __init__(self, *a, **k):
            super().__init__()
            self.bert = nn.Linear(2, 2)
            self.projection = nn.Linear(2, 2)
            self.mlp_head = nn.Linear(2, 1)

    def fake_dataset(texts, labels, tokenizer, max_length, *a, **k):
        captured.setdefault("max_length", max_length)
        raise Stop

    kwargs = {} if model_cfg is None else {"model_cfg": model_cfg}
    with mock.patch.object(distilbert_model, "AutoTokenizer") as tk, \
         mock.patch.object(distilbert_model, "DistilBERTClassifier", FakeModel), \
         mock.patch.object(distilbert_model, "TokenizedDataset", fake_dataset):
        tk.from_pretrained.return_value = FakeTok()
        try:
            distilbert_model.train_distilbert(
                train_token_strings=["a b c"] * 4, train_labels=np.array([0, 1, 0, 1]),
                val_token_strings=["a b"] * 2, val_labels=np.array([0, 1]),
                model_name="stub", cfg=CFG, seed=42, device=torch.device("cpu"),
                config_key="bert_scratch", **kwargs)
        except Stop:
            pass
    return captured.get("max_length")


def test_finetuning_tokenises_at_the_resolved_length_at_runtime(ibm_aml):
    """The end-to-end claim, not a source-text assertion.

    Without the resolved config this reproduces the original defect exactly:
    fine-tuning tokenises at 256 while evaluation and export use 280.
    """
    resolved = train_mod.resolve_model_config("bert_scratch")
    assert _capture_finetune_max_length(resolved) == 280
    assert _capture_finetune_max_length(None) == 256


# --- skip-guard provenance -------------------------------------------------

def _skip_guard_source():
    return inspect.getsource(train_mod.run_experiment)


def test_mismatched_fingerprint_still_refuses():
    src = _skip_guard_source()
    assert "recorded is not None and recorded != INPUT_FINGERPRINT" in src


def test_unrecorded_provenance_refuses_when_inputs_are_fingerprintable():
    """The hole that let two generations coexist.

    Every results.json written before 2026-09-27 has input_fingerprint=None.
    The guard only fired when `recorded` was non-None, so it skipped all of
    them silently -- reporting stale runs as complete.
    """
    src = _skip_guard_source()
    assert 'recorded is None and INPUT_FINGERPRINT not in (None, "unknown")' in src


def test_paysim_without_a_fingerprint_can_still_skip():
    """PaySim never sets INPUT_FINGERPRINT, so the new check must not fire
    there or every completed PaySim seed would be forced to retrain."""
    src = _skip_guard_source()
    assert 'INPUT_FINGERPRINT not in (None, "unknown")' in src, \
        "the check must be conditional on the inputs being fingerprintable"


def test_notebook_11_isolates_generation_and_resume():
    import nbformat as nbf
    nb = nbf.read("notebooks/11_ibm_aml_colab_training.ipynb", as_version=4)
    source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert 'RUN_SCOPE = f"results/ibm_aml/runs/{EXPECTED_FINGERPRINT}/{RUN_ID}"' in source
    assert '"--only", RUN_SCOPE' in source
    assert 'BASE_ENV["TRIE_RUN_ID"] = RUN_ID' in source
    assert '"--expected", EXPECTED_FINGERPRINT' in source
    assert 'project_python(' in source
    assert '!python' not in source
