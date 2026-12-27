"""Amendment 1 of the SAML-D study (three_view_v2) on tiny inputs built by the real pipeline (CPU):
every encoder and head trains through the registered functions with a positive weight of 1 and
nothing else changed; v1's MLM backbones and baselines are carried over with their hashes; the
analysis compares v2 with v1 and applies the amendment's checks."""
import contextlib
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from saml_d_synthetic import make_inputs
from test_saml_d_fusion import frame, labels_of, write_scope, write_typology
from src.eth_phish import fusion as b4e_fusion
from src.provenance import atomic_json, sha256
from src.saml_d import encoders as enc
from src.saml_d import fusion as fu
from src.saml_d import three_view_v2 as v2

TINY = {
    "temporal": {**enc.CONFIG["temporal"], "hidden_size": 8, "output_dim": 8, "mlp_hidden_dims": [8],
                 "batch_size": 32, "max_epochs": 2, "patience": 2},
    "semantic": {**enc.CONFIG["semantic"], "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                 "intermediate_size": 32, "mlm_epochs": 1, "mlm_batch_size": 32, "cls_projection_dim": 8,
                 "mlp_hidden_dims": [8], "batch_size": 32, "max_epochs": 2, "patience": 2},
    "structural": {**enc.CONFIG["structural"], "hidden": 8, "fanout": [3, 2], "batch_size": 32,
                   "mlp_hidden_dims": [8], "max_epochs": 2, "patience": 2},
}
CPU = torch.device("cpu")
TINY_HEAD = {**fu.HEAD, "batch_size": 64, "max_epochs": 2, "warmup_steps": 1, "lr": 1e-2}


def quiet(message):
    return None


@pytest.fixture(scope="module")
def inputs_dir(tmp_path_factory):
    return make_inputs(tmp_path_factory.mktemp("saml_d_v2"))[2]


@pytest.fixture(autouse=True)
def single_process_mlm(monkeypatch):
    """Windows cannot pickle the MLM collator into worker processes."""
    from torch.utils.data import DataLoader
    from src.semantic_encoder.models import bert_scratch_model

    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False)
        return DataLoader(*args, **kwargs)
    monkeypatch.setattr(bert_scratch_model, "DataLoader", loader)


def run(view, inputs_dir, scope, v1_scope, config=None):
    return v2.run_encoder(view, 42, inputs_dir=inputs_dir, scope=scope, v1_scope=v1_scope,
                          config=config or TINY[view], device=CPU, log=quiet)


# ── Encoders ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("view", v2.VIEWS)
def test_each_view_trains_with_weight_one_and_is_sealed(view, inputs_dir, tmp_path):
    scope, before = tmp_path / "v2", enc.pos_weight
    record = run(view, inputs_dir, scope, tmp_path / "v1")
    assert enc.pos_weight is before
    directory = enc.run_dir(scope, view, 42)
    labels = np.load(inputs_dir / "temporal" / "train_sequences.npz")["labels"]
    loss = json.loads((directory / v2.LOSS_RECORD).read_text())
    assert loss["pos_weight_used"] == 1.0 and loss["loss"] == "unweighted"
    assert loss["registered_pos_weight"] == pytest.approx((labels == 0).sum() / labels.sum())
    assert loss["registered_pos_weight"] > 1.0
    assert loss["train_samples"] == len(labels) and loss["train_positives"] == int(labels.sum())
    result = json.loads((directory / "results.json").read_text())
    assert set(result["metrics"]) == {"train", "val", "test"}             # the full study, test included
    assert result["identity"]["config"]["loss"] == "unweighted" and result["identity"]["config"]["amendment"] == 1
    registered = {k: v for k, v in result["identity"]["config"].items() if k not in ("loss", "amendment")}
    assert registered == TINY[view] and result["identity"]["code"] == enc.code_hash()
    assert record == json.loads((directory / v2.SEAL).read_text()) and record["val_ap"] == result["best_val_ap"]
    assert record["max_epochs"] == 2 and record["epochs_run"] == len(result["history"])
    assert v2.encoder_done(scope, view, 42, inputs_dir, TINY[view])
    assert run(view, inputs_dir, scope, tmp_path / "v1") is None            # complete: skipped
    with pytest.raises(RuntimeError, match="different configuration"):
        run(view, inputs_dir, scope, tmp_path / "v1", config={**TINY[view], "max_epochs": 3})


def test_the_weight_is_the_only_difference_from_the_registered_run(inputs_dir, tmp_path, monkeypatch):
    """Control: with the registered weight left in place, the amendment's path reproduces the
    registered trainer exactly; with the swap, the same path gives a different model."""
    enc.train_temporal(42, inputs_dir=inputs_dir, scope=tmp_path / "registered", config=TINY["temporal"],
                       device=CPU, log=quiet)
    registered = np.load(enc.run_dir(tmp_path / "registered", "temporal", 42) / "embeddings.npz")

    @contextlib.contextmanager
    def weight_left_in_place(record_path):
        atomic_json(record_path, {"loss": "unweighted", "pos_weight_used": 1.0, "registered_pos_weight": 9.0})
        yield
    with monkeypatch.context() as patch:
        patch.setattr(v2, "unweighted_encoder", weight_left_in_place)
        run("temporal", inputs_dir, tmp_path / "control", tmp_path / "v1")
    control = np.load(enc.run_dir(tmp_path / "control", "temporal", 42) / "embeddings.npz")
    run("temporal", inputs_dir, tmp_path / "treatment", tmp_path / "v1")
    treatment = np.load(enc.run_dir(tmp_path / "treatment", "temporal", 42) / "embeddings.npz")
    for name in registered.files:
        assert np.array_equal(registered[name], control[name]), name
    assert not np.array_equal(registered["test_probs"], treatment["test_probs"])
    assert np.array_equal(registered["test_labels"], treatment["test_labels"])


def test_swap_restores_the_name_after_an_error(tmp_path):
    before = enc.pos_weight
    with v2.unweighted_encoder(tmp_path / "loss.json"):
        assert float(enc.pos_weight(np.array([0, 0, 0, 1]), CPU)) == 1.0
        assert json.loads((tmp_path / "loss.json").read_text())["registered_pos_weight"] == 3.0
    assert enc.pos_weight is before
    with pytest.raises(ZeroDivisionError):
        with v2.unweighted_encoder(tmp_path / "loss.json"):
            1 / 0
    assert enc.pos_weight is before


def test_seal_refuses_a_run_the_amendment_did_not_train(tmp_path):
    ident = {"config": {"max_epochs": 2}}
    atomic_json(tmp_path / "results.json", {"identity": ident, "best_epoch": 1, "best_val_ap": 0.5, "history": [{}]})
    with pytest.raises(RuntimeError, match="not trained by the amendment module"):
        v2.seal(tmp_path, "temporal", ident)
    atomic_json(tmp_path / v2.LOSS_RECORD, {"loss": "unweighted", "pos_weight_used": 241.0, "registered_pos_weight": 241.0})
    with pytest.raises(RuntimeError, match="the loss received 241.0"):
        v2.seal(tmp_path, "temporal", ident)
    atomic_json(tmp_path / v2.LOSS_RECORD, {"loss": "unweighted", "pos_weight_used": 1.0, "registered_pos_weight": 241.0})
    assert v2.seal(tmp_path, "temporal", ident)["pos_weight_used"] == 1.0
    with pytest.raises(RuntimeError, match="different configuration"):
        v2.seal(tmp_path, "temporal", {"config": {"max_epochs": 3}})


def test_semantic_reuses_the_v1_backbone_or_pretrains_again(inputs_dir, tmp_path, monkeypatch):
    from src.semantic_encoder.models import bert_scratch_model
    calls = []
    real = bert_scratch_model.pretrain_mlm_scratch

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(bert_scratch_model, "pretrain_mlm_scratch", spy)
    v1 = tmp_path / "v1"
    enc.train_semantic(42, inputs_dir=inputs_dir, scope=v1, config=TINY["semantic"], device=CPU, log=quiet)
    assert len(calls) == 1
    source = enc.run_dir(v1, "semantic", 42) / v2.BACKBONE

    record = run("semantic", inputs_dir, tmp_path / "reused", v1)
    assert len(calls) == 1                                                 # no second pretraining
    assert record["mlm_backbone"]["source"] == "three_view_v1"
    assert record["mlm_backbone"]["files"] == v2.backbone_files(source) and "config.json" in record["mlm_backbone"]["files"]
    copied = enc.run_dir(tmp_path / "reused", "semantic", 42) / v2.BACKBONE
    (copied / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="no longer matches"):
        v2.backbone_record(copied.parent)

    record = run("semantic", inputs_dir, tmp_path / "fresh", tmp_path / "no_v1")
    assert len(calls) == 2                                                 # the registered pretraining ran
    assert record["mlm_backbone"]["source"] == "pretrained_in_three_view_v2"


def test_backbone_copy_replaces_a_folder_without_a_model(tmp_path):
    source = enc.run_dir(tmp_path / "v1", "semantic", 42) / v2.BACKBONE
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    target = tmp_path / "run"
    target.mkdir()
    v2.place_backbone(tmp_path / "v1", target, 42, quiet)                 # no weights: not a backbone
    assert not (target / v2.BACKBONE).exists()
    (source / "model.safetensors").write_bytes(b"weights")
    (target / v2.BACKBONE).mkdir()                                         # left by an interrupted pretraining
    v2.place_backbone(tmp_path / "v1", target, 42, quiet)
    assert v2.backbone_record(target) == {"source": "three_view_v1", "files": v2.backbone_files(source)}
    assert not [p for p in target.iterdir() if p.name.endswith(".tmp")]


# ── Fusion heads ─────────────────────────────────────────────────────────────

def test_head_swap_changes_only_the_criterion_weight():
    before = b4e_fusion.nn
    with v2.unweighted_head() as seen:
        criterion = b4e_fusion.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(9.0))
        assert float(criterion.pos_weight) == 1.0 and seen == [9.0]
        assert b4e_fusion.nn.Linear is torch.nn.Linear and b4e_fusion.nn.Sequential is torch.nn.Sequential
        with pytest.raises(RuntimeError, match="no class weight"):
            b4e_fusion.nn.BCEWithLogitsLoss()
    assert b4e_fusion.nn is before is torch.nn
    with pytest.raises(ZeroDivisionError):
        with v2.unweighted_head():
            1 / 0
    assert b4e_fusion.nn is before


def seal_encoders(scope, inputs, seeds=fu.SEEDS):
    """Turn the synthetic encoder folders of write_scope into sealed three_view_v2 runs."""
    for view in v2.VIEWS:
        for seed in seeds:
            directory = enc.run_dir(scope, view, seed)
            ident = enc.identity(view, seed, inputs, v2.v2_config(view))
            result = json.loads((directory / "results.json").read_text())
            atomic_json(directory / "results.json", {**result, "identity": ident, "best_epoch": 3, "best_val_ap": 0.5,
                                                     "history": [{}] * 4})
            atomic_json(directory / v2.LOSS_RECORD, {"loss": "unweighted", "pos_weight_used": 1.0,
                                                     "registered_pos_weight": 9.0})
            if view == "semantic":
                (directory / v2.BACKBONE).mkdir()
                (directory / v2.BACKBONE / "config.json").write_text("{}")
            v2.seal(directory, view, ident)


def synthetic_inputs(tmp_path):
    inputs = tmp_path / "inputs"
    write_typology(inputs)
    atomic_json(inputs / "inputs.json", {"files": {}})
    return inputs


def test_heads_train_unweighted_and_match_the_registered_loop_otherwise(tmp_path, monkeypatch):
    monkeypatch.setattr(fu, "HEAD", TINY_HEAD)
    inputs = synthetic_inputs(tmp_path)
    write_scope(tmp_path / "a", (42,), np.random.default_rng(0))
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    shutil.copytree(tmp_path / "a", tmp_path / "c")
    # Every head here trains on the CPU: on a GPU machine the registered loop would otherwise pick CUDA,
    # whose dropout draws from another random stream, and the control could not match it.
    fu.heads(scope=tmp_path / "a", seeds=(42,), device=CPU)                # the registered loop, weighted

    with pytest.raises(RuntimeError, match="not a sealed three_view_v2 run"):
        v2.heads(scope=tmp_path / "b", seeds=(42,), device=CPU)
    seal_encoders(tmp_path / "b", inputs, (42,))
    seal_encoders(tmp_path / "c", inputs, (42,))

    @contextlib.contextmanager
    def weight_left_in_place():
        yield [9.0]
    with monkeypatch.context() as patch:                                   # control: no swap
        patch.setattr(v2, "unweighted_head", weight_left_in_place)
        v2.heads(scope=tmp_path / "b", seeds=(42,), device=CPU)
    v2.heads(scope=tmp_path / "c", seeds=(42,), device=CPU)                # treatment
    for subset in fu.SUBSETS:
        files = {s: np.load(tmp_path / s / "fusion" / subset / "seed_42" / "predictions.npz") for s in "abc"}
        for name in files["a"].files:
            assert np.array_equal(files["a"][name], files["b"][name]), (subset, name)
        assert not np.array_equal(files["a"]["test_scores"], files["c"]["test_scores"])
        assert np.array_equal(files["a"]["test_labels"], files["c"]["test_labels"])
        metrics = json.loads((tmp_path / "c" / "fusion" / subset / "seed_42" / "metrics.json").read_text())
        assert metrics["loss"] == "unweighted" and metrics["pos_weight_used"] == 1.0 and metrics["amendment"] == 1
        n = len(labels_of("train"))
        assert metrics["registered_pos_weight"] == pytest.approx((n - labels_of("train").sum()) / labels_of("train").sum())
        registered = json.loads((tmp_path / "a" / "fusion" / subset / "seed_42" / "metrics.json").read_text())
        assert set(metrics) - set(registered) == {"amendment", "loss", "pos_weight_used", "registered_pos_weight"}
    assert b4e_fusion.nn is torch.nn
    v2.heads(scope=tmp_path / "c", seeds=(42,), device=CPU)                # complete: skipped
    shutil.copytree(tmp_path / "a" / "fusion", tmp_path / "d" / "fusion")
    with pytest.raises(RuntimeError, match="different head configuration or loss"):
        v2.heads(scope=tmp_path / "d", seeds=(42,), device=CPU)           # a weighted head in a v2 scope


# ── Carried over from v1, and the analysis ───────────────────────────────────

def lf_sha256(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@pytest.fixture()
def study(tmp_path, monkeypatch):
    """A complete synthetic three_view_v1 (analysed) and a sealed three_view_v2 without heads."""
    monkeypatch.setattr(fu, "HEAD", TINY_HEAD)
    monkeypatch.setattr(fu, "BUDGET", 50)
    inputs = synthetic_inputs(tmp_path)
    v1, scope = tmp_path / "three_view_v1", tmp_path / "three_view_v2"
    write_scope(v1, fu.SEEDS, np.random.default_rng(0))
    fu.heads(scope=v1, device=CPU)
    fu.analyze(scope=v1, inputs=inputs)
    write_scope(scope, fu.SEEDS, np.random.default_rng(1))
    shutil.rmtree(scope / "baselines")
    seal_encoders(scope, inputs)
    return inputs, v1, scope


def test_baselines_are_copied_from_v1_with_hashes(study):
    inputs, v1, scope = study
    with pytest.raises(RuntimeError, match="the reported three_view_v1 results have"):
        v2.v1_frame(v1)                                                    # not the pinned v1 file
    reported = v2.v1_frame(v1, lf_sha256(v1 / "per_seed.csv"))
    record = v2.copy_baselines(v1, scope, reported)
    assert len(record) == 50 and set(record) == set(v2.baseline_files())
    note = json.loads((scope / "baselines" / v2.BASELINE_NOTE).read_text())
    assert note["v1_revision"] == v2.V1_REVISION and note["files"] == record
    for file, digest in record.items():
        assert sha256(scope / "baselines" / file) == digest == sha256(v1 / "baselines" / file)
    assert v2.copy_baselines(v1, scope, reported) == record                # idempotent
    altered = reported.copy()
    altered.loc[(altered.model == "xgb_hop") & (altered.seed == 42) & (altered.split == "test"), "ap"] += 0.01
    with pytest.raises(RuntimeError, match="that three_view_v1 reported"):
        v2.copy_baselines(v1, scope, altered)
    (scope / "baselines" / "lr_hop" / "seed_42" / "metrics.json").write_text("{}")
    with pytest.raises(RuntimeError, match="differs from the three_view_v1 file"):
        v2.copy_baselines(v1, scope, reported)
    (v1 / "baselines" / "count_n" / "seed_789" / "predictions.npz").unlink()
    with pytest.raises(RuntimeError, match="baselines missing"):
        v2.copy_baselines(v1, scope, reported)
    with pytest.raises(RuntimeError, match="is missing"):
        v2.v1_frame(scope)


def test_analyze_runs_the_registered_analysis_and_compares_with_v1(study, capsys):
    inputs, v1, scope = study
    pinned = lf_sha256(v1 / "per_seed.csv")
    v2.prepare(v1, scope, pinned)
    with pytest.raises(RuntimeError, match="incomplete.*head S seed 42"):
        v2.analyze(scope, v1, inputs, pinned)
    v2.heads(scope=scope, device=CPU)
    assert v2.missing_runs(scope, inputs) == []
    amendment = v2.analyze(scope, v1, inputs, pinned)
    out = capsys.readouterr().out
    assert "Amendment 1" in out and "U2 encoder_temporal" in out and "Registered checks re-evaluated" in out
    for name in ("per_seed.csv", "summary.csv", "contrasts.csv", "checks.json", "recall_breakdown.csv"):
        assert (scope / name).exists()                                     # the registered analysis ran
    table = pd.read_csv(scope / "v2_vs_v1.csv")
    assert len(table) == 20 and set(table.model) == set(v2.COMPARED) and set(table.split) == {"val", "test"}
    a, b = pd.read_csv(v1 / "per_seed.csv"), pd.read_csv(scope / "per_seed.csv")
    row = table[(table.model == "STG") & (table.split == "test")].iloc[0]

    def mean(f):
        return f[(f.model == "STG") & (f.split == "test")].ap.mean()
    assert row.v1_mean == pytest.approx(mean(a)) and row.mean_delta == pytest.approx(mean(b) - mean(a))
    verdicts = pd.read_csv(scope / "contrasts_v1_v2.csv")
    assert len(verdicts) == 14 and set(verdicts.id) == set(fu.CONTRASTS)
    registered = pd.read_csv(v1 / "contrasts.csv").set_index(["id", "split"])
    for _, r in verdicts.iterrows():
        assert r.v1_mean == pytest.approx(registered.loc[(r.id, r.split), "mean_delta"])
        assert r.v1_verdict == registered.loc[(r.id, r.split), "verdict"]
    assert amendment == json.loads((scope / "amendment_checks.json").read_text())
    assert amendment["checks"]["U1"]["passed"] and amendment["checks"]["U1"]["runs"] == 50
    assert set(amendment["checks"]) == {"U1", "U2", "U3", "U4", "U5", "R2"} and "passed" not in amendment["checks"]["U4"]
    assert amendment["checks"]["R2"]["v2"] == 0.5 and not amendment["checks"]["R2"]["passed"]   # synthetic seals
    assert set(amendment["readings_test"]) == set(fu.CONTRASTS)
    assert amendment["mlm_backbones"] == {str(seed): "pretrained_in_three_view_v2" for seed in fu.SEEDS}
    assert amendment["at_epoch_limit"] == []
    v2.status(scope, inputs)
    assert "fusion heads: 35/35 complete" in capsys.readouterr().out


def test_amendment_checks_follow_the_registered_rules(tmp_path):
    v1 = frame()
    better = frame(deltas={"T": 0.45, "ST": 0.451, "G": 0.70, "TG": 0.72, "SG": 0.71, "STG": 0.72})
    for f, encoder_ap in ((v1, {"temporal": 0.30, "structural": 0.60, "semantic": 0.40}),
                          (better, {"temporal": 0.70, "structural": 0.80, "semantic": 0.35})):
        for view, ap in encoder_ap.items():
            f.loc[f.model == f"encoder_{view}", "ap"] = ap
    table, verdicts = v2.compare(v1, better), v2.contrast_table(v1, better)
    scope = tmp_path
    for view in v2.VIEWS:
        for seed in v2.SEEDS:
            atomic_json(enc.run_dir(scope, view, seed) / v2.SEAL, {
                "pos_weight_used": 1.0, "registered_pos_weight": 241.0, "max_epochs": 30,
                "best_epoch": 30 if (view, seed) == ("structural", 123) else 12, "mlm_backbone": {"source": "three_view_v1"},
                "val_ap": {"temporal": 0.7163, "structural": 0.80}.get(view, 0.4)})
    for subset in fu.SUBSETS:
        for seed in v2.SEEDS:
            atomic_json(scope / "fusion" / subset / f"seed_{seed}" / "metrics.json",
                        {"pos_weight_used": 1.0, "registered_pos_weight": 241.0})
    result = v2.evaluate_amendment(scope, table, verdicts)
    checks = result["checks"]
    assert checks["U1"]["passed"] and checks["U2"]["passed"] and checks["U3"]["passed"] and checks["U5"]["passed"]
    assert checks["U2"]["mean_delta"] == pytest.approx(0.40) and checks["U4"]["verdict"] == "hurts"
    assert result["at_epoch_limit"] == ["structural seed 123"]
    assert checks["R2"]["passed"] and checks["R2"]["gap"] == pytest.approx(0.0023)        # within 0.005 of 0.7140
    assert checks["R2"]["structural_seed_42"]["gap"] == pytest.approx(0.80 - 0.8262)
    assert result["readings_test"]["C3"]["reading"] == "same under both losses"            # TG - T adds in both
    c1 = result["readings_test"]["C1"]                                                      # ST - T: +0.01 -> +0.001
    assert (c1["v1"], c1["v2"]) == ("adds", "adds") or c1["reading"].startswith("depends")
    flipped = v2.contrast_table(v1, frame(deltas={"TG": 0.20}))                             # TG - T: adds -> hurts
    reading = v2.evaluate_amendment(scope, table, flipped)["readings_test"]["C3"]
    assert (reading["v1"], reading["v2"]) == ("adds", "hurts") and reading["reading"].startswith("depends")

    seal = enc.run_dir(scope, "temporal", 42) / v2.SEAL
    atomic_json(seal, {**json.loads(seal.read_text()), "val_ap": 0.7200})
    assert not v2.evaluate_amendment(scope, table, verdicts)["checks"]["R2"]["passed"]     # 0.006 away

    worse = v1.copy()
    worse.loc[worse.model == "encoder_temporal", "ap"] = 0.25
    assert not v2.evaluate_amendment(scope, v2.compare(v1, worse), verdicts)["checks"]["U2"]["passed"]
    atomic_json(scope / "fusion" / "ST" / "seed_256" / "metrics.json", {"pos_weight_used": 241.0, "registered_pos_weight": 241.0})
    assert not v2.evaluate_amendment(scope, table, verdicts)["checks"]["U1"]["passed"]
    moved = better.copy()
    moved.loc[(moved.model == "xgb_hop") & (moved.seed == 42), "ap"] += 0.01
    with pytest.raises(RuntimeError, match="baseline xgb_hop differs"):
        v2.compare(v1, moved)


def test_scope_and_pins_are_the_amendments():
    assert v2.SCOPE.name == "three_view_v2" and v2.V1_SCOPE.name == "three_view_v1" and v2.SCOPE != v2.V1_SCOPE
    assert v2.INPUTS == enc.INPUTS and v2.SEEDS == enc.SEEDS == (42, 123, 456, 256, 789) and v2.VIEWS == enc.VIEWS
    assert len(v2.V1_REVISION) == 40 and len(v2.V1_PER_SEED_SHA256) == 64
    assert v2.v2_config("temporal") == {**enc.CONFIG["temporal"], "amendment": 1, "loss": "unweighted"}
    assert v2.COMPARED == ("encoder_semantic", "encoder_temporal", "encoder_structural") + fu.SUBSETS
