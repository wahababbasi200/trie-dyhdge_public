"""Tests for the N-view fusion trainer (train_fusion_v3).

The load-bearing property is the two-view equivalence contract: with
views = (semantic, temporal), v3 must be bit-for-bit identical to v2 —
identical parameter initialisation AND identical training trajectory. The
tests prove it on synthetic data; scripts/verify_v3_matches_v2.py proves it
on the real PaySim embeddings."""

import numpy as np
import pytest
import torch

import src.fusion.train_fusion as v1
from src.fusion.train_fusion_v2 import FusionConfig
from src.fusion.train_fusion_v2 import train_one as train_v2
from src.fusion.train_fusion_v3 import (
    PROTECTED_EXPERIMENTS,
    ConcatFusionN,
    GatedFusionN,
    WeightedSumFusionN,
    build_model,
    load_views_n,
    run,
    train_one,
)


# ── Synthetic data (v2 layout and v3 layout built from the same arrays) ─────

def _arrays(n=600, dim=16, seed=0, n_views=2):
    rng = np.random.default_rng(seed)
    data = {}
    for split, size in (("train", n), ("val", n // 3), ("test", n // 3)):
        y = (rng.random(size) < 0.2).astype(np.float32)
        signal = y[:, None] * 1.5
        views = [(rng.normal(size=(size, dim)) + signal).astype(np.float32)
                 for _ in range(n_views)]
        data[split] = {"views": views, "y": y, "account_ids": np.arange(size)}
    return data


def _as_v2(data):
    return {s: {"X_sem": d["views"][0], "X_tem": d["views"][1],
                "y": d["y"], "account_ids": d["account_ids"]}
            for s, d in data.items()}


def _as_v3(data):
    return {s: {"X": list(d["views"]), "y": d["y"], "account_ids": d["account_ids"]}
            for s, d in data.items()}


def _fast_cfg(**overrides):
    kwargs = dict(name="t", batch_size=64, max_epochs=2, evals_per_epoch=4,
                  smooth_window=2, patience_evals=50, hidden_dims=(8,))
    kwargs.update(overrides)
    return FusionConfig(**kwargs)


# ── Parameter-identity with the v1/v2 model classes ──────────────────────────

def _same_params(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    pa, pb = list(a.parameters()), list(b.parameters())
    return (len(pa) == len(pb)
            and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(pa, pb)))


def test_concat_two_views_is_parameter_identical_to_v1():
    torch.manual_seed(7)
    old = v1.ConcatFusion(16, [8], 0.3)
    torch.manual_seed(7)
    new = ConcatFusionN(16, 2, [8], 0.3)
    assert _same_params(old, new)


def test_weighted_two_views_is_parameter_identical_to_v1():
    torch.manual_seed(7)
    old = v1.WeightedSumFusion(16, [8], 0.3)
    torch.manual_seed(7)
    new = WeightedSumFusionN(16, 2, [8], 0.3)
    assert _same_params(old, new)


def test_gated_two_views_uses_the_original_class():
    torch.manual_seed(7)
    old = v1.GatedFusion(16, [8], 0.3)
    torch.manual_seed(7)
    new = build_model("gated", 16, 2, [8], 0.3)
    assert isinstance(new, v1.GatedFusion)
    assert _same_params(old, new)


def test_gated_n_requires_at_least_three_views():
    with pytest.raises(ValueError, match="N>=3"):
        GatedFusionN(16, 2, [8], 0.3)


def test_two_view_forward_matches_v1_exactly():
    x1, x2 = torch.randn(32, 16), torch.randn(32, 16)
    for strategy, old_cls in (("concat", v1.ConcatFusion),
                              ("weighted", v1.WeightedSumFusion),
                              ("gated", v1.GatedFusion)):
        torch.manual_seed(3)
        old = old_cls(16, [8], 0.0)
        torch.manual_seed(3)
        new = build_model(strategy, 16, 2, [8], 0.0)
        old.eval(), new.eval()
        with torch.no_grad():
            assert torch.equal(old(x1, x2), new(x1, x2)), strategy


# ── Two-view training equivalence with v2 ────────────────────────────────────

@pytest.mark.parametrize("strategy", ["concat", "gated", "weighted"])
def test_two_view_training_is_bit_identical_to_v2(tmp_path, strategy):
    raw = _arrays()
    cfg = _fast_cfg()
    a = train_v2(strategy, 42, _as_v2(raw), cfg, torch.device("cpu"),
                 tmp_path / "v2" / strategy)
    b = train_one(strategy, 42, _as_v3(raw), cfg, torch.device("cpu"),
                  tmp_path / "v3" / strategy)
    for key in ("val_pr_auc", "test_pr_auc", "val_threshold", "best_step",
                "n_evals", "best_val_pr_auc", "best_smoothed_val_pr_auc"):
        assert a[key] == b[key], key
    assert [p["val_ap"] for p in a["val_curve"]] == [p["val_ap"] for p in b["val_curve"]]


# ── Three-view behaviour ─────────────────────────────────────────────────────

def test_gated_three_view_gates_are_a_convex_combination():
    torch.manual_seed(0)
    model = GatedFusionN(16, 3, [8], 0.0)
    views = [torch.randn(4, 16) for _ in range(3)]
    gates = torch.softmax(
        model.gate(torch.cat(views, dim=1)).view(-1, 3, 16), dim=1)
    assert torch.allclose(gates.sum(dim=1), torch.ones(4, 16), atol=1e-6)
    assert model(*views).shape == (4,)


@pytest.mark.parametrize("strategy", ["concat", "gated", "weighted"])
def test_three_view_training_runs_and_records_views(tmp_path, strategy):
    raw = _arrays(n_views=3)
    metrics = train_one(strategy, 42, _as_v3(raw), _fast_cfg(),
                        torch.device("cpu"), tmp_path / strategy,
                        views=("semantic", "temporal", "structural"))
    assert metrics["views"] == ["semantic", "temporal", "structural"]
    assert 0.0 <= metrics["test_pr_auc"] <= 1.0

    ckpt = torch.load(tmp_path / strategy / "fusion_model.pt", weights_only=False)
    assert set(ckpt["scalers"]) == {"semantic", "temporal", "structural"}
    assert ckpt["views"] == ["semantic", "temporal", "structural"]


def test_three_view_training_is_seed_deterministic(tmp_path):
    raw = _arrays(n_views=3)
    views = ("semantic", "temporal", "structural")
    a = train_one("gated", 123, _as_v3(raw), _fast_cfg(), torch.device("cpu"),
                  tmp_path / "a", views=views)
    b = train_one("gated", 123, _as_v3(raw), _fast_cfg(), torch.device("cpu"),
                  tmp_path / "b", views=views)
    assert a["val_pr_auc"] == b["val_pr_auc"]
    assert a["test_pr_auc"] == b["test_pr_auc"]
    assert a["best_step"] == b["best_step"]


# ── Guards ───────────────────────────────────────────────────────────────────

def test_completed_paysim_trees_are_protected():
    for name in PROTECTED_EXPERIMENTS:
        with pytest.raises(ValueError, match="completed PaySim results"):
            run(_fast_cfg(), seeds=[42], strategies=["concat"],
                views=("semantic", "temporal"), experiment=name)


def test_fewer_than_two_views_is_rejected():
    with pytest.raises(ValueError, match="at least two views"):
        load_views_n(42, views=("semantic",))
