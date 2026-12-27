import json

import numpy as np
import pytest
import torch

from scripts.fetch_fusion_embeddings import required_files
from scripts.run_fusion_experiment import gate, summarise
from src.fusion.train_fusion_v2 import (
    CONFIGS,
    CONTROL,
    FETCHED_EMBEDDINGS,
    STABLE,
    FusionConfig,
    _lr_at,
    resolve_embeddings_root,
    train_one,
)


# ── Download selection ───────────────────────────────────────────────────────

def test_fetch_selects_embeddings_only_and_includes_train_split():
    names = required_files()
    assert len(names) == len(set(names)) == 5 * 2 * 4
    assert sum(n.endswith("train.npz") for n in names) == 10
    assert all(n.startswith("results/fusion/embeddings/") for n in names)
    assert not any(n.startswith("dataset/") or n.endswith(".pt") or n.endswith(".safetensors")
                   for n in names)


def test_fetch_seed_subset_is_proportional():
    assert len(required_files(seeds=(42,))) == 8


# ── Configuration ────────────────────────────────────────────────────────────

def test_control_reproduces_v1_training_semantics():
    # v1: lr 1e-3, no warmup, no decay, one val measurement per epoch,
    # raw-argmax selection, patience 5, max 50 epochs, batch 128.
    assert (CONTROL.lr, CONTROL.warmup_steps, CONTROL.weight_decay) == (1e-3, 0, 0.0)
    assert (CONTROL.evals_per_epoch, CONTROL.smooth_window) == (1, 1)
    assert (CONTROL.patience_evals, CONTROL.max_epochs, CONTROL.batch_size) == (5, 50, 128)


def test_stable_changes_only_optimisation_and_selection():
    # Capacity must be identical, or a difference is not attributable to the fix.
    assert STABLE.hidden_dims == CONTROL.hidden_dims
    assert STABLE.dropout == CONTROL.dropout
    assert STABLE.batch_size == CONTROL.batch_size
    assert STABLE.pos_weight_mode == CONTROL.pos_weight_mode
    assert STABLE.evals_per_epoch > CONTROL.evals_per_epoch
    assert STABLE.smooth_window > CONTROL.smooth_window
    assert STABLE.lr < CONTROL.lr and STABLE.warmup_steps > 0


def test_pos_weight_modes():
    cfg = FusionConfig(name="x")
    assert cfg.pos_weight(10_000, 100) == pytest.approx(100.0)
    assert FusionConfig(name="x", pos_weight_mode="sqrt").pos_weight(10_000, 100) == pytest.approx(10.0)
    assert FusionConfig(name="x", pos_weight_mode="none").pos_weight(10_000, 100) == 1.0
    assert FusionConfig(name="x", pos_weight_mode="32").pos_weight(10_000, 100) == 32.0


def test_fingerprint_tracks_every_field():
    a = FusionConfig(name="a")
    assert a.fingerprint() == FusionConfig(name="a").fingerprint()
    assert a.fingerprint() != FusionConfig(name="a", dropout=0.4).fingerprint()


def test_warmup_ramps_then_holds():
    cfg = FusionConfig(name="w", lr=1e-3, warmup_steps=100)
    assert _lr_at(1, cfg) == pytest.approx(1e-5)
    assert _lr_at(50, cfg) == pytest.approx(5e-4)
    assert _lr_at(100, cfg) == pytest.approx(1e-3)
    assert _lr_at(10_000, cfg) == pytest.approx(1e-3)
    assert _lr_at(1, FusionConfig(name="n", lr=1e-3)) == pytest.approx(1e-3)


# ── Training ─────────────────────────────────────────────────────────────────

def _synthetic(n=600, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    data = {}
    for split, size in (("train", n), ("val", n // 3), ("test", n // 3)):
        y = (rng.random(size) < 0.2).astype(np.float32)
        signal = y[:, None] * 1.5
        data[split] = {
            "X_sem": (rng.normal(size=(size, dim)) + signal).astype(np.float32),
            "X_tem": (rng.normal(size=(size, dim)) + signal).astype(np.float32),
            "y": y,
            "account_ids": np.arange(size),
        }
    return data


@pytest.mark.parametrize("strategy", ["concat", "gated", "weighted"])
def test_train_one_writes_metrics_checkpoint_and_curve(tmp_path, strategy):
    cfg = FusionConfig(name="t", batch_size=64, max_epochs=2, evals_per_epoch=4,
                       smooth_window=2, patience_evals=50, hidden_dims=(8,))
    out = tmp_path / strategy / "seed_42"
    metrics = train_one(strategy, 42, _synthetic(), cfg, torch.device("cpu"), out)

    assert (out / "results.json").is_file() and (out / "fusion_model.pt").is_file()
    for key in ("val_pr_auc", "test_pr_auc", "best_step", "best_epoch",
                "selected_fraction", "config_fingerprint", "val_curve"):
        assert key in metrics
    # 600 rows at batch 64 -> 10 steps/epoch; interval floor(10/4) = 2, so 5
    # measurements per epoch over 2 epochs. Flooring may exceed evals_per_epoch,
    # never undershoot it.
    assert metrics["eval_interval"] == 2
    assert len(metrics["val_curve"]) == 10 >= cfg.evals_per_epoch * cfg.max_epochs
    assert metrics["config"]["name"] == "t"
    assert 0.0 < metrics["selected_fraction"] <= 1.0
    # the saved threshold from val is the one applied to test
    assert metrics["val_threshold"] == metrics["test_threshold"]


def test_checkpoint_carries_scalers_and_config(tmp_path):
    cfg = FusionConfig(name="t", batch_size=64, max_epochs=1, evals_per_epoch=2,
                       hidden_dims=(8,))
    out = tmp_path / "concat" / "seed_42"
    train_one("concat", 42, _synthetic(), cfg, torch.device("cpu"), out)
    ckpt = torch.load(out / "fusion_model.pt", weights_only=False)
    assert ckpt["strategy"] == "concat"
    assert ckpt["config"]["name"] == "t"
    assert set(ckpt["scaler_sem"]) == {"mean", "std"}
    assert (ckpt["scaler_sem"]["std"] > 0).all()


def test_completed_run_is_skipped_unless_overwritten(tmp_path):
    cfg = FusionConfig(name="t", batch_size=64, max_epochs=1, evals_per_epoch=2,
                       hidden_dims=(8,))
    out = tmp_path / "concat" / "seed_42"
    first = train_one("concat", 42, _synthetic(), cfg, torch.device("cpu"), out)
    marker = json.loads((out / "results.json").read_text())
    marker["sentinel"] = True
    (out / "results.json").write_text(json.dumps(marker))

    skipped = train_one("concat", 42, _synthetic(), cfg, torch.device("cpu"), out)
    assert skipped.get("sentinel") is True

    redone = train_one("concat", 42, _synthetic(), cfg, torch.device("cpu"), out,
                       overwrite=True)
    assert "sentinel" not in redone
    assert redone["val_pr_auc"] == pytest.approx(first["val_pr_auc"])


def test_same_seed_and_config_is_deterministic(tmp_path):
    cfg = FusionConfig(name="t", batch_size=64, max_epochs=1, evals_per_epoch=2,
                       hidden_dims=(8,))
    runs = [train_one("concat", 42, _synthetic(), cfg, torch.device("cpu"),
                      tmp_path / f"r{i}" / "seed_42") for i in range(2)]
    assert runs[0]["val_pr_auc"] == pytest.approx(runs[1]["val_pr_auc"])
    assert runs[0]["test_pr_auc"] == pytest.approx(runs[1]["test_pr_auc"])


def test_finer_cadence_can_select_inside_the_first_epoch(tmp_path):
    """The v1 pathology: with one eval per epoch the earliest selectable point is
    epoch 1.0, so an optimum before that is unreachable."""
    data = _synthetic()
    coarse = train_one("concat", 42, data, FusionConfig(
        name="coarse", batch_size=64, max_epochs=2, evals_per_epoch=1,
        hidden_dims=(8,)), torch.device("cpu"), tmp_path / "coarse" / "seed_42")
    fine = train_one("concat", 42, data, FusionConfig(
        name="fine", batch_size=64, max_epochs=2, evals_per_epoch=5,
        patience_evals=50, hidden_dims=(8,)), torch.device("cpu"),
        tmp_path / "fine" / "seed_42")
    assert coarse["best_epoch"] >= 1.0
    assert min(p["epoch"] for p in fine["val_curve"]) < 1.0
    assert len(fine["val_curve"]) > len(coarse["val_curve"])


def test_a_single_training_step_still_produces_one_evaluation(tmp_path):
    """The interval is floored to >= 1, so even a one-step run has a checkpoint to
    select. This is what makes the `best_state is None` guard unreachable."""
    cfg = FusionConfig(name="t", batch_size=256, max_epochs=1, evals_per_epoch=1,
                       hidden_dims=(8,))
    data = _synthetic(n=60)
    for split in ("train", "val", "test"):  # guarantee both classes in every split
        size = len(data[split]["y"])
        data[split]["y"] = np.tile([0.0, 1.0], size // 2).astype(np.float32)
    metrics = train_one("concat", 42, data, cfg, torch.device("cpu"),
                        tmp_path / "c" / "seed_42")
    assert metrics["steps_per_epoch"] == 1
    assert metrics["n_evals"] == 1
    assert metrics["best_step"] == 1


# ── Reporting and gate ───────────────────────────────────────────────────────

def _fake_results(config, evals_before, val_sd_seed_offsets, n_curve=16):
    """Curve of n_curve measurements at steps 1..n_curve, with the selected
    checkpoint placed so that exactly `evals_before` of them precede it."""
    per_seed = {}
    for seed, off in zip([42, 123, 456, 256, 789], val_sd_seed_offsets):
        per_seed[seed] = {
            "val_pr_auc": 0.95 + off,
            "test_pr_auc": 0.94 + off,
            "best_step": evals_before + 1,
            "best_epoch": 2.0,
            "selected_fraction": 0.5,
            "val_curve": [{"step": s, "epoch": s / 8, "val_ap": 0.9, "smoothed": 0.9}
                          for s in range(1, n_curve + 1)],
        }
    return {config: {"concat": per_seed}}


def test_summarise_counts_evals_before_selection():
    results = _fake_results("stable", evals_before=4, val_sd_seed_offsets=[0] * 5)
    block = summarise(results)["stable"]["per_strategy"]["concat"]
    assert block["n_seeds"] == 5
    assert block["min_evals_before_selection"] == 4
    assert summarise(results)["stable"]["mean_evals_per_run"] == 16


def test_gate_needs_both_configs():
    summary = summarise(_fake_results("stable", 4, [0] * 5))
    assert gate(summary)["evaluated"] is False


def test_gate_fails_when_stable_still_selects_at_first_eval():
    results = {}
    results.update(_fake_results("control", 4, [0.0, 0.01, -0.01, 0.0, 0.0]))
    results.update(_fake_results("stable", 0, [0.0, 0.0, 0.0, 0.0, 0.0]))
    # the pathology: the selected checkpoint is the very first measurement
    assert all(m["best_step"] == 1 for m in results["stable"]["concat"].values())
    outcome = gate(summarise(results))
    assert outcome["evaluated"] is True
    assert outcome["checks"]["G1_no_run_selects_at_first_eval"]["passed"] is False
    assert outcome["passed"] is False


def test_gate_passes_when_pathology_fixed_and_val_sd_not_worse():
    results = {}
    results.update(_fake_results("control", 4, [0.0, 0.01, -0.01, 0.005, -0.005]))
    results.update(_fake_results("stable", 4, [0.0, 0.001, -0.001, 0.0, 0.0]))
    outcome = gate(summarise(results))
    assert outcome["passed"] is True
    assert outcome["checks"]["G2_val_seed_sd_not_worse"]["passed"] is True


def test_gate_criteria_never_read_test_ap():
    results = {}
    results.update(_fake_results("control", 4, [0.0, 0.01, -0.01, 0.005, -0.005]))
    results.update(_fake_results("stable", 4, [0.0, 0.001, -0.001, 0.0, 0.0]))
    baseline = gate(summarise(results))
    for strategy in results.values():
        for per_seed in strategy.values():
            for metrics in per_seed.values():
                metrics["test_pr_auc"] = 0.10  # wreck test; the gate must not move
    assert gate(summarise(results)) == baseline


def test_registered_configs_are_exactly_control_and_stable():
    assert set(CONFIGS) == {"control", "stable"}


# ── Embeddings-root resolution ───────────────────────────────────────────────

def test_explicit_root_wins_when_it_exists(tmp_path):
    assert resolve_embeddings_root(tmp_path) == tmp_path


def test_missing_explicit_root_fails_loudly(tmp_path):
    """An unset shell variable or a typo must stop the run, never fall through
    to a different embeddings tree."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_embeddings_root(tmp_path / "nope")


def test_default_prefers_verified_cache_when_present():
    resolved = resolve_embeddings_root(None)
    if FETCHED_EMBEDDINGS.is_dir():
        assert resolved == FETCHED_EMBEDDINGS
    else:
        assert resolved is None
