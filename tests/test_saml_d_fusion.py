"""SAML-D fusion heads, the registered contrasts and checks, and the typology recall breakdown,
on synthetic score files."""
import json

import numpy as np
import pandas as pd
import pytest

from src.provenance import sha256
from src.saml_d import encoders as enc
from src.saml_d import fusion as fu

N = {"train": 400, "val": 200, "test": 200}


def ids_of(split):
    offset = {"train": 0, "val": 400, "test": 600}[split]
    return np.arange(offset, offset + N[split])


def labels_of(split):
    return (np.arange(N[split]) % 10 == 0).astype(np.int8)


def write_scope(scope, seeds, rng):
    for seed in seeds:
        for view in fu.LETTER.values():
            directory = enc.run_dir(scope, view, seed)
            directory.mkdir(parents=True)
            arrays, metrics = {}, {}
            for split in N:
                emb = rng.normal(size=(N[split], 4)).astype(np.float32)
                emb[:, 0] += 3.0 * labels_of(split)
                probs = rng.random(N[split])
                arrays.update({f"{split}_account_ids": ids_of(split), f"{split}_embeddings": emb,
                               f"{split}_probs": probs.astype(np.float32), f"{split}_labels": labels_of(split)})
                metrics[split] = enc.M.alert_metrics(labels_of(split), probs)
            np.savez_compressed(directory / "embeddings.npz", **arrays)
            (directory / "results.json").write_text(json.dumps(
                {"embeddings_sha256": sha256(directory / "embeddings.npz"), "metrics": metrics}))
        for name in fu.BASELINES:
            directory = scope / "baselines" / name / f"seed_{seed}"
            directory.mkdir(parents=True)
            scores = {s: rng.random(N[s]) + labels_of(s) for s in ("val", "test")}
            np.savez_compressed(directory / "predictions.npz", **{f"{s}_scores": scores[s] for s in scores},
                                **{f"{s}_account_ids": ids_of(s) for s in scores},
                                **{f"{s}_labels": labels_of(s) for s in scores})
            (directory / "metrics.json").write_text(json.dumps(
                {s: enc.M.alert_metrics(labels_of(s), scores[s]) for s in scores}))


def write_typology(inputs):
    inputs.mkdir(parents=True)
    rows = []
    for split in N:
        lab = labels_of(split)
        typ = np.where(lab == 1, np.where(np.arange(N[split]) % 20 == 0, "Behavioural_Change_1", "Fan_Out"), "")
        rows.append(pd.DataFrame({"sample_id": ids_of(split), "split": split, "label": lab, "typology": typ,
                                  "role_receiver": lab, "role_sender": np.zeros_like(lab), "prior_positive": 0}))
    pd.concat(rows).to_parquet(inputs / "typology.parquet", index=False)


def test_heads_and_analyze_run_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    write_scope(tmp_path, fu.SEEDS, rng)
    write_typology(tmp_path / "inputs")
    monkeypatch.setattr(fu, "HEAD", {**fu.HEAD, "batch_size": 64, "max_epochs": 2, "warmup_steps": 1, "lr": 1e-2})
    fu.heads(scope=tmp_path)
    m = json.loads((tmp_path / "fusion" / "STG" / "seed_42" / "metrics.json").read_text())
    assert m["val"]["ap"] > 0.5
    monkeypatch.setattr(fu, "BUDGET", 50)
    checks = fu.analyze(scope=tmp_path, inputs=tmp_path / "inputs")
    assert set(checks) == {"A1", "R1", "P1", "P2", "P3", "P4"}
    contrasts = pd.read_csv(tmp_path / "contrasts.csv")
    assert set(contrasts["id"]) == set(fu.CONTRASTS) and set(contrasts["split"]) == {"val", "test"}
    breakdown = pd.read_csv(tmp_path / "recall_breakdown.csv")
    groups = breakdown[(breakdown.by == "group") & (breakdown.split == "test")]
    assert set(groups["value"]) == {"behavioural_change", "structure"}
    assert breakdown["recall"].between(0, 1).all()


def test_breakdown_refuses_labels_that_disagree(tmp_path):
    rng = np.random.default_rng(1)
    write_scope(tmp_path, fu.SEEDS, rng)
    write_typology(tmp_path / "inputs")
    ty = pd.read_parquet(tmp_path / "inputs" / "typology.parquet")
    ty.loc[ty.sample_id == 401, "label"] = 1
    ty.to_parquet(tmp_path / "inputs" / "typology.parquet", index=False)
    with pytest.raises(RuntimeError, match="disagree"):
        fu.recall_breakdown(tmp_path, tmp_path / "inputs")


def frame(encoder_val_ap=0.2, deltas=None):
    rows = []
    for i, seed in enumerate(fu.SEEDS):
        jitter = 0.002 * (i - 2)
        for split in ("val", "test"):
            for view in fu.LETTER.values():
                rows.append({"model": f"encoder_{view}", "seed": seed, "split": split, "ap": encoder_val_ap})
            base = {"S": 0.20, "T": 0.25, "G": 0.60, "ST": 0.26, "SG": 0.61, "TG": 0.62, "STG": 0.60,
                    "xgb_hop": 0.70, "xgb_own": 0.4, "xgb_w30": 0.3, "lr_hop": 0.5, "count_n": 0.1}
            base.update(deltas or {})
            for model, ap in base.items():
                rows.append({"model": model, "seed": seed, "split": split,
                             "ap": ap + jitter * (model in ("ST", "TG", "STG"))})
    return pd.DataFrame(rows)


def test_contrasts_and_checks_read_the_registered_rules():
    f = frame()
    c = fu.contrasts(f)
    assert c["C3"]["verdict"] == "adds" and c["C5"]["verdict"] == "hurts"
    checks = fu.evaluate_checks(f, c)
    assert checks["A1"]["passed"] and checks["P1"]["passed"] and checks["P2"]["passed"] and checks["P3"]["passed"]
    assert checks["P4"]["passed"]                                    # STG - G is not "adds"


def test_checks_fail_on_their_registered_conditions():
    f = frame(encoder_val_ap=0.01, deltas={"S": 0.3, "STG": 0.9, "TG": 0.3})
    checks = fu.evaluate_checks(f, fu.contrasts(f))
    assert not checks["A1"]["passed"] and not checks["P1"]["passed"]
    assert not checks["P3"]["passed"] and not checks["P4"]["passed"]


def test_every_subset_and_contrast_is_defined():
    assert fu.SUBSETS == ("S", "T", "G", "ST", "SG", "TG", "STG")
    for left, right in fu.CONTRASTS.values():
        assert {left, right} <= set(fu.SUBSETS + fu.BASELINES)
    assert fu.CONTRASTS["C1"] == ("ST", "T")
