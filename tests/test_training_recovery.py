"""Small real CPU training/recovery tests; all artifacts stay in pytest temp dirs."""
import json
import numpy as np
import pytest
import torch
from transformers import AutoModel, AutoTokenizer, BertModel

from src.semantic_encoder.models import bert_scratch_model as scratch
from src.semantic_encoder.models import distilbert_model as finetune
from src.fusion import export_embeddings as export


@pytest.fixture
def tiny_bert(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    # Windows cannot pickle the current production lambda collator. Test the
    # training/recovery loop with synchronous loading and tiny synthetic data.
    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False)
        return torch.utils.data.DataLoader(*args, **kwargs)
    monkeypatch.setattr(scratch, "DataLoader", loader)
    monkeypatch.setattr(finetune, "DataLoader", loader)
    cfg = {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
           "intermediate_size": 16, "max_length": 16, "mlm_epochs": 1,
           "mlm_batch_size": 4, "mlm_probability": 1.0}
    tokenizer = scratch.build_scratch_tokenizer()
    domain = [t for t in tokenizer.get_vocab() if t not in tokenizer.all_special_tokens]
    texts = [" ".join(domain[:12])] * 8
    return tmp_path, cfg, tokenizer, texts


def _enable_scaler_restore_probe(monkeypatch, checkpoint, populated):
    """Exercise real enabled GradScaler state loading without allocating CUDA tensors."""
    saved = torch.load(checkpoint, map_location="cpu")
    assert saved["scaler_state"] == {}  # The first run really used CPU/no AMP.
    expected = {"scale": 2048.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                "growth_interval": 2000, "_growth_tracker": 7}
    if populated:
        saved["scaler_state"] = expected
        torch.save(saved, checkpoint)
    # Training code goes through src.amp_compat, which picks whichever AMP API
    # the installed torch exposes (2.2 pinned vs 2.3 local vs 2.8 on Colab).
    # Build the probe scaler through that same helper rather than naming a
    # version-specific class: the modern device-aware scaler only arrived in
    # torch 2.3, so naming it directly passed on the 2.3 dev machine and failed
    # on the pinned 2.2 server, which lacks it. Capture the original before the
    # monkeypatch below replaces it, or this recurses.
    from src import amp_compat
    build_scaler = amp_compat.grad_scaler
    monkeypatch.setattr(torch.cuda.amp.common, "amp_definitely_not_available", lambda: False)
    scalers, loaded = [], []

    def enabled_scaler(*args, **kwargs):
        scaler = build_scaler(enabled=True)
        original_load = scaler.load_state_dict

        def load(state):
            loaded.append(state)
            original_load(state)  # Real PyTorch raises if an enabled scaler gets {}.

        scaler.load_state_dict = load
        scalers.append(scaler)
        return scaler

    monkeypatch.setattr(amp_compat, "grad_scaler",
                        lambda enabled=True: enabled_scaler())
    return scalers, loaded, expected


@pytest.mark.parametrize("populated_scaler", [False, True])
def test_completed_mlm_checkpoint_regenerates_missing_backbone(tiny_bert, monkeypatch, populated_scaler):
    root, cfg, tokenizer, texts = tiny_bert
    saved, checkpoint = root / "backbone", root / "mlm_ckpt"
    with monkeypatch.context() as interrupt:
        def interrupted_save(*args, **kwargs):
            raise RuntimeError("interrupted before backbone export")
        interrupt.setattr(BertModel, "save_pretrained", interrupted_save)
        with pytest.raises(RuntimeError, match="interrupted before backbone"):
            scratch.pretrain_mlm_scratch(texts, saved, cfg, device=torch.device("cpu"),
                                        checkpoint_path=checkpoint)
    assert json.loads((checkpoint / "progress.json").read_text())["epoch_done"] == 1
    # Recovery must export the finished checkpoint, without another training epoch.
    def no_more_training(*args, **kwargs):
        raise AssertionError("completed MLM was trained again")
    monkeypatch.setattr(scratch.BertForMaskedLM, "forward", no_more_training)
    scalers, loaded, expected_scaler = _enable_scaler_restore_probe(
        monkeypatch, checkpoint / "checkpoint.pt", populated_scaler)
    checkpoint_bytes = (checkpoint / "checkpoint.pt").read_bytes()
    scratch.pretrain_mlm_scratch(texts, saved, cfg, device=torch.device("cpu"),
                                checkpoint_path=checkpoint)
    assert scalers[0].is_enabled()
    assert loaded == ([expected_scaler] if populated_scaler else [])
    if populated_scaler:
        assert scalers[0].state_dict() == expected_scaler
    assert (checkpoint / "checkpoint.pt").read_bytes() == checkpoint_bytes
    model = AutoModel.from_pretrained(saved, local_files_only=True)
    AutoTokenizer.from_pretrained(saved, local_files_only=True)
    state = torch.load(checkpoint / "checkpoint.pt", map_location="cpu")
    assert torch.equal(model.embeddings.word_embeddings.weight,
                       state["model_state"]["bert.embeddings.word_embeddings.weight"])


@pytest.mark.parametrize("populated_scaler", [False, True])
def test_finetune_resume_preserves_early_stopping(tiny_bert, monkeypatch, populated_scaler):
    import sklearn.metrics
    root, scratch_cfg, tokenizer, texts = tiny_bert
    backbone = root / "backbone"
    BertModel(scratch.build_scratch_config(scratch_cfg, len(tokenizer))).save_pretrained(backbone)
    tokenizer.save_pretrained(backbone)
    config = {"models": {"bert_scratch": {"cls_projection_dim": 8, "max_length": 16,
                                          "ft_max_epochs": 4},
                         "downstream_mlp": {"hidden_dims": [8], "dropout": 0.0},
                         "training": {"batch_size": 4, "early_stopping_patience": 1}}}
    monkeypatch.setattr(sklearn.metrics, "average_precision_score", lambda *args: 0.5)
    args = dict(train_token_strings=texts, val_token_strings=texts,
                train_labels=np.array([0, 1] * 4), val_labels=np.array([0, 1] * 4),
                model_name=str(backbone), cfg=config, seed=42,
                device=torch.device("cpu"), checkpoint_path=root / "ft_ckpt",
                config_key="bert_scratch")
    model, first = finetune.train_distilbert(**args)
    assert len(first["train_loss"]) == 2
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def no_more_training(*args, **kwargs):
        raise AssertionError("early-stopped FT was trained again")
    monkeypatch.setattr(finetune.DistilBERTClassifier, "forward", no_more_training)
    scalers, loaded, expected_scaler = _enable_scaler_restore_probe(
        monkeypatch, root / "ft_ckpt/checkpoint.pt", populated_scaler)
    resumed, second = finetune.train_distilbert(**args)
    assert scalers[0].is_enabled()
    assert loaded == ([expected_scaler] if populated_scaler else [])
    if populated_scaler:
        assert scalers[0].state_dict() == expected_scaler
    assert first == second
    assert all(torch.equal(expected[k], v) for k, v in resumed.state_dict().items())


@pytest.mark.parametrize("encoder", ["semantic", "temporal"])
def test_requested_missing_checkpoint_fails(encoder, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "SEMANTIC_ARTIFACTS", tmp_path / "semantic")
    monkeypatch.setattr(export, "TEMPORAL_ARTIFACTS", tmp_path / "temporal")
    fn = export.export_semantic if encoder == "semantic" else export.export_temporal
    with pytest.raises(FileNotFoundError):
        fn(42, 4, torch.device("cpu"))


@pytest.mark.parametrize("encoder", ["semantic", "temporal"])
def test_empty_export_selection_fails(encoder, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "SEMANTIC_ARTIFACTS", tmp_path / "semantic")
    monkeypatch.setattr(export, "TEMPORAL_ARTIFACTS", tmp_path / "temporal")
    monkeypatch.setattr("sys.argv", ["export", "--encoder", encoder])
    with pytest.raises(RuntimeError, match="No completed"):
        export.main()


def test_cached_export_is_validated_and_atomic_write_preserves_previous_file(tmp_path, monkeypatch):
    args = (tmp_path, "train", ["b", "a"], np.zeros((2, 128)),
            np.array([0.8, 0.2]), np.array([1, 0]))
    export._save_split(*args)
    path = tmp_path / "train.npz"
    assert export._cached_pr_auc(path) == 1.0
    original = path.read_bytes()
    def interrupt(stream, **kwargs):
        stream.write(b"partial")
        raise OSError("disk full")
    monkeypatch.setattr(export.np, "savez_compressed", interrupt)
    with pytest.raises(OSError, match="disk full"):
        export._save_split(*args)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
    path.write_bytes(b"broken zip")
    with pytest.raises(RuntimeError, match="Invalid cached export"):
        export._cached_pr_auc(path)


# --- AMP API selection across torch versions --------------------------------

def test_grad_scaler_falls_back_when_torch_amp_has_no_gradscaler(monkeypatch):
    """Simulate the pinned torch 2.2 server.

    torch.amp.GradScaler arrived in 2.3. infra/requirements-train.txt pins
    2.2.0, so the server exposes torch.amp WITHOUT GradScaler while the dev
    machine (2.3) and Colab (2.8) both have it. A test that names the modern
    API directly therefore passes locally and fails on the pinned environment,
    which is exactly what happened.
    """
    import torch

    from src import amp_compat

    if hasattr(torch.amp, "GradScaler"):
        monkeypatch.delattr(torch.amp, "GradScaler")
    assert not hasattr(torch.amp, "GradScaler")

    scaler = amp_compat.grad_scaler(enabled=False)
    assert isinstance(scaler, torch.cuda.amp.GradScaler)


def test_autocast_falls_back_when_torch_amp_has_no_autocast(monkeypatch):
    import torch

    from src import amp_compat

    if hasattr(torch.amp, "autocast"):
        monkeypatch.delattr(torch.amp, "autocast")
    with amp_compat.autocast(enabled=False):
        pass


def test_the_recovery_probe_does_not_name_a_version_specific_api():
    """Guard the regression directly: the probe must go through amp_compat."""
    import inspect

    source = inspect.getsource(_enable_scaler_restore_probe)
    assert "torch.amp.GradScaler" not in source, \
        "naming torch.amp.GradScaler breaks on the pinned torch 2.2 server"
    assert "amp_compat.grad_scaler" in source


def test_resumed_backbone_export_is_byte_identical(tiny_bert):
    """A runtime can die after MLM finishes but before fine-tuning does.

    On resume, the completed MLM checkpoint re-exports the backbone, and the
    fine-tuning checkpoint's provenance records a hash of exactly those files.
    If the re-export were not byte-identical, every such resume would be
    refused with a provenance mismatch hours into a Colab run.
    """
    from src.provenance import checkpoint_identity, model_files

    root, cfg, tokenizer, texts = tiny_bert
    backbone, mlm = root / "backbone", root / "mlm_ckpt"
    scratch.pretrain_mlm_scratch(texts, backbone, cfg, device=torch.device("cpu"),
                                 checkpoint_path=mlm, input_fingerprint="fp")
    original = model_files(backbone)
    ft_config = {"phase": "ft", "max_length": 16}
    checkpoint_identity(root / "ft_ckpt", "fp", ft_config, model_source=backbone)

    # Resume path: completed checkpoint present, so no epoch runs and the
    # backbone is exported again from the checkpoint's weights.
    scratch.pretrain_mlm_scratch(texts, backbone, cfg, device=torch.device("cpu"),
                                 checkpoint_path=mlm, input_fingerprint="fp")
    assert model_files(backbone) == original
    # ...so fine-tuning's recorded identity still matches, and resume proceeds.
    checkpoint_identity(root / "ft_ckpt", "fp", ft_config, model_source=backbone)
