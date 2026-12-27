"""B4E fusion heads and the registered analysis, on synthetic embeddings."""
import json

import numpy as np
import pandas as pd
import pytest

from src.eth_phish import encoders as enc
from src.eth_phish import fusion as fu
from src.provenance import sha256


def _write_view(scope, view, seed, rng, signal):
    directory = enc.run_dir(scope, view, seed)
    directory.mkdir(parents=True)
    arrays, metrics = {}, {}
    for split, n in (("train", 400), ("val", 200), ("test", 200)):
        labels = (np.arange(n) % 10 == 0).astype(np.int8)
        emb = rng.normal(size=(n, 4)).astype(np.float32)
        emb[:, 0] += signal * labels
        arrays.update({f"{split}_account_ids": np.arange(n), f"{split}_embeddings": emb,
                       f"{split}_probs": rng.random(n).astype(np.float32), f"{split}_labels": labels})
        metrics[split] = {"ap": 0.5}
    np.savez_compressed(directory / "embeddings.npz", **arrays)
    (directory / "results.json").write_text(json.dumps({"embeddings_sha256": sha256(directory / "embeddings.npz"),
                                                        "metrics": metrics}))


def test_assemble_standardises_on_train_and_checks_alignment():
    view = {s: (np.arange(3), np.array([[1.0], [3.0], [5.0]]) + (10 if s != "train" else 0), np.array([0, 1, 0]))
            for s in fu.SPLITS}
    data = fu.assemble([view, view])
    assert data["train"][1][:, 0] == pytest.approx([-1.2247, 0.0, 1.2247], abs=1e-4)
    assert data["val"][1].shape == (3, 2)
    other = {**view, "val": (np.array([0, 2, 1]), view["val"][1], view["val"][2])}
    with pytest.raises(ValueError):
        fu.assemble([view, other])


def test_heads_train_skip_and_refuse_a_changed_configuration(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for view in fu.LETTER.values():
        _write_view(tmp_path, view, 42, rng, signal=3.0)
    monkeypatch.setattr(fu, "HEAD", {**fu.HEAD, "batch_size": 64, "max_epochs": 5, "warmup_steps": 1, "lr": 1e-2})
    fu.heads(scope=tmp_path, subsets=("T", "ST", "STG"), seeds=(42,))
    m = json.loads((tmp_path / "fusion" / "STG" / "seed_42" / "metrics.json").read_text())
    assert m["val"]["ap"] > 0.5                       # the planted signal is found
    pred = np.load(tmp_path / "fusion" / "STG" / "seed_42" / "predictions.npz")
    assert pred["test_scores"].shape == (200,)
    fu.heads(scope=tmp_path, subsets=("T",), seeds=(42,))    # completed: skipped
    monkeypatch.setattr(fu, "HEAD", {**fu.HEAD, "max_epochs": 4})
    with pytest.raises(RuntimeError, match="different head configuration"):
        fu.heads(scope=tmp_path, subsets=("T",), seeds=(42,))


def _frame(encoder_val_ap=0.2, deltas=None):
    deltas = deltas or {}
    rows = []
    for i, seed in enumerate(fu.SEEDS):
        jitter = 0.002 * (i - 2)
        for split in ("val", "test"):
            for view in fu.LETTER.values():
                rows.append({"model": f"encoder_{view}", "seed": seed, "split": split, "ap": encoder_val_ap})
            base = {"S": 0.20, "T": 0.25, "G": 0.15, "ST": 0.26, "SG": 0.22, "TG": 0.30, "STG": 0.31,
                    "xgb_full": 0.29, "xgb_w30": 0.2, "rf": 0.25, "lr": 0.1}
            base.update(deltas)
            for model, ap in base.items():
                rows.append({"model": model, "seed": seed, "split": split, "ap": ap + jitter * (model in ("ST", "TG"))})
    return pd.DataFrame(rows)


def test_contrasts_and_checks_read_the_registered_rules():
    frame = _frame()
    c = fu.contrasts(frame)
    assert c["C3"]["verdict"] == "adds" and c["C3"]["mean_delta"] == pytest.approx(0.05, abs=1e-9)
    checks = fu.evaluate_checks(frame, c)
    assert checks["A1"]["passed"]
    assert checks["P1"]["passed"] and checks["P2"]["passed"]
    assert checks["R1"]["verdict"] in ("adds", "not detected", "hurts")


def test_checks_fail_when_an_encoder_is_undertrained():
    frame = _frame(encoder_val_ap=0.01)
    checks = fu.evaluate_checks(frame, fu.contrasts(frame))
    assert not checks["A1"]["passed"]


def test_every_subset_and_contrast_is_defined():
    assert fu.SUBSETS == ("S", "T", "G", "ST", "SG", "TG", "STG")
    for left, right in fu.CONTRASTS.values():
        assert left in fu.SUBSETS + ("xgb_full",) and right in fu.SUBSETS + ("xgb_full",)
