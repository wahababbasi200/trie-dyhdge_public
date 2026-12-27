"""Tests for scripts/saml_d_results_review.py: the weighted AP, the paired wording and the file checks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import saml_d_results_review as R  # noqa: E402
from src.eth_phish import metrics as M  # noqa: E402


def test_weighted_ap_matches_sklearn_with_ties_and_zero_weights():
    rng = np.random.default_rng(0)
    labels = (rng.random(3000) < 0.05).astype(int)
    for scores in (rng.random(3000), rng.integers(0, 12, 3000).astype(float)):   # distinct, then heavily tied
        prepared = R.prepare(scores, labels)
        for _ in range(5):
            weights = np.bincount(rng.integers(0, 3000, 3000), minlength=3000).astype(float)   # has zeros
            expected = average_precision_score(labels, scores, sample_weight=weights)
            assert abs(R.weighted_ap(prepared, weights) - expected) < 1e-12
        assert abs(R.weighted_ap(prepared, np.ones(3000)) - average_precision_score(labels, scores)) < 1e-12


def test_paired_wording():
    assert R.paired([0.10, 0.12, 0.09, 0.11, 0.10])["verdict"] == "adds"
    assert R.paired([-0.10, -0.12, -0.09, -0.11, -0.10])["verdict"] == "hurts"
    result = R.paired([0.10, -0.12, 0.09, -0.11, 0.02])
    assert result["verdict"] == "not detected" and result["positive_seeds"] == 3


def write_scope(scope, rng):
    """A tiny scope with the real layout: every head and baseline, five seeds, two splits."""
    rows, truth = [], {}
    for split, n in (("val", 1500), ("test", 2000)):
        truth[split] = (np.arange(n), (rng.random(n) < 0.04).astype(np.int8))
    for model in R.HEADS + R.BASE:
        for seed in R.SEEDS:
            arrays = {}
            for split, (ids, labels) in truth.items():
                scores = rng.random(len(ids)) + labels * rng.random()
                arrays.update({f"{split}_scores": scores, f"{split}_account_ids": ids, f"{split}_labels": labels})
                rows.append({"model": model, "seed": seed, "split": split, **M.alert_metrics(labels, scores)})
            target = R.prediction_file(scope, model, seed)
            target.parent.mkdir(parents=True)
            np.savez(target, **arrays)
    for model in R.ENCODERS:
        rows += [{"model": model, "seed": seed, "split": split, **rows[0], "model": model, "seed": seed,
                  "split": split} for seed in R.SEEDS for split in ("val", "test")]
    frame = pd.DataFrame(rows)
    frame.to_csv(scope / "per_seed.csv", index=False)
    saved = []
    for split in ("test", "val"):
        pivot = frame[frame.split == split].pivot(index="seed", columns="model", values="ap").loc[list(R.SEEDS)]
        for cid, (left, right) in R.REGISTERED.items():
            saved.append({"id": cid, "split": split, **R.paired((pivot[left] - pivot[right]).to_numpy())})
    pd.DataFrame(saved).to_csv(scope / "contrasts.csv", index=False)
    return frame


def test_check_passes_on_consistent_files_and_fails_on_bad_ones(tmp_path):
    frame = write_scope(tmp_path, np.random.default_rng(1))
    result = R.check(tmp_path, frame)
    assert result["per_seed_complete"] and result["prediction_files_rescored"] == 60
    assert max(result["max_abs_gap_vs_per_seed"].values()) < 1e-12

    target = R.prediction_file(tmp_path, "STG", 456)
    arrays = dict(np.load(target))
    arrays["test_labels"] = 1 - arrays["test_labels"]
    np.savez(target, **arrays)
    with pytest.raises(RuntimeError, match="ids or labels differ"):
        R.check(tmp_path, frame)

    arrays["test_labels"] = 1 - arrays["test_labels"]                 # restore, then break a saved verdict
    np.savez(target, **arrays)
    saved = pd.read_csv(tmp_path / "contrasts.csv")
    saved.loc[(saved.id == "C1") & (saved.split == "test"), "verdict"] = "no such verdict"
    saved.to_csv(tmp_path / "contrasts.csv", index=False)
    with pytest.raises(RuntimeError, match="verdict"):
        R.check(tmp_path, frame)


def test_incomplete_per_seed_is_reported(tmp_path):
    frame = write_scope(tmp_path, np.random.default_rng(2))
    assert not R.check(tmp_path, frame[~((frame.model == "encoder_semantic") & (frame.seed == 42))])["per_seed_complete"]


def test_bootstrap_writes_to_the_given_directory_and_refuses_to_overwrite(tmp_path):
    scope, out = tmp_path / "scope", tmp_path / "out"
    scope.mkdir()
    write_scope(scope, np.random.default_rng(3))
    result = R.bootstrap(scope, 3, out)
    assert (out / "bootstrap_test.json").exists() and (out / "bootstrap_test.npz").exists()
    assert set(result) == set(R.REGISTERED) | set(R.DESCRIPTIVE)
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        R.bootstrap(scope, 3, out)
