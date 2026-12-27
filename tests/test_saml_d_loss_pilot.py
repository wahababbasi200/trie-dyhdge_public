"""SAML-D loss pilot on tiny inputs built by the real pipeline (CPU): the registered trainers run
with the intended positive weight, never touch the test period, and leave the module as it was;
the checks and the decision follow the registered rule."""
import json

import numpy as np
import pytest
import torch

from saml_d_synthetic import make_inputs
from src.provenance import atomic_json
from src.saml_d import encoders as enc
from src.saml_d import loss_pilot as lp

TINY = {
    "temporal": {**enc.CONFIG["temporal"], "hidden_size": 8, "output_dim": 8, "mlp_hidden_dims": [8],
                 "batch_size": 32, "max_epochs": 2, "patience": 2},
    "structural": {**enc.CONFIG["structural"], "hidden": 8, "fanout": [3, 2], "batch_size": 32,
                   "mlp_hidden_dims": [8], "max_epochs": 2, "patience": 2},
}
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def inputs_dir(tmp_path_factory):
    return make_inputs(tmp_path_factory.mktemp("saml_d_pilot"))[2]


def quiet(message):
    return None


@pytest.mark.parametrize("view", lp.VIEWS)
def test_control_and_treatment_differ_only_in_the_weight(view, inputs_dir, tmp_path):
    scope = tmp_path / "pilot"
    rows = {loss: lp.run(view, loss, inputs_dir=inputs_dir, scope=scope, config=TINY[view], device=CPU, log=quiet)
            for loss in lp.LOSSES}
    labels = np.load(inputs_dir / "temporal" / "train_sequences.npz")["labels"]
    assert rows["weighted"]["pos_weight_used"] == pytest.approx((labels == 0).sum() / labels.sum())
    assert rows["weighted"]["pos_weight_used"] > 1.0 and rows["unweighted"]["pos_weight_used"] == 1.0
    for loss, row in rows.items():
        directory = lp.run_dir(scope, view, loss)
        result = json.loads((directory / "results.json").read_text())
        assert set(result["metrics"]) == {"train", "val"}                     # no test score exists
        assert row["val_ap"] == result["best_val_ap"] and 0 < row["val_ap"] <= 1
        assert row["identity"]["config"]["pilot_loss"] == loss
        assert not any((directory / name).exists() for name in lp.HEAVY)
        assert lp.run(view, loss, inputs_dir=inputs_dir, scope=scope, config=TINY[view], device=CPU, log=quiet) is None
    a, b = (dict(rows[loss]["identity"]["config"]) for loss in lp.LOSSES)
    a.pop("pilot_loss"), b.pop("pilot_loss")
    assert a == b and rows["weighted"]["identity"]["code"] == rows["unweighted"]["identity"]["code"] == enc.code_hash()
    with pytest.raises(RuntimeError, match="different configuration"):
        lp.run(view, "weighted", inputs_dir=inputs_dir, scope=scope, config={**TINY[view], "max_epochs": 3},
               device=CPU, log=quiet)


def test_patch_guards_the_test_period_and_restores_the_module(inputs_dir):
    before = (enc.pos_weight, enc.SPLITS, enc.load_sequences, enc.snapshot)
    edges, _, num_accounts, periods = enc.load_graph(inputs_dir)
    with lp.patched("unweighted", inputs_dir) as used:
        assert enc.SPLITS == ("train", "val")
        assert float(enc.pos_weight(np.array([0, 0, 0, 1]), CPU)) == 1.0 and used["pos_weight"] == 1.0
        assert len(enc.load_sequences(inputs_dir, "val")) == 4
        with pytest.raises(RuntimeError, match="must not load the test sequences"):
            enc.load_sequences(inputs_dir, "test")
        with pytest.raises(RuntimeError, match="test period"):
            enc.snapshot(edges, periods["test"], num_accounts)
        enc.snapshot(edges, periods["val"], num_accounts)
    assert (enc.pos_weight, enc.SPLITS, enc.load_sequences, enc.snapshot) == before
    with lp.patched("weighted", inputs_dir) as used:
        assert float(enc.pos_weight(np.array([0, 0, 0, 1]), CPU)) == 3.0 and used["pos_weight"] == 3.0
    with pytest.raises(ZeroDivisionError):
        with lp.patched("unweighted", inputs_dir):
            1 / 0
    assert (enc.pos_weight, enc.SPLITS, enc.load_sequences, enc.snapshot) == before
    with pytest.raises(ValueError, match="Unknown loss"):
        with lp.patched("focal", inputs_dir):
            pass


def test_only_the_two_registered_views_run(inputs_dir, tmp_path):
    with pytest.raises(ValueError, match="pilot covers"):
        lp.run("semantic", "unweighted", inputs_dir=inputs_dir, scope=tmp_path, device=CPU, log=quiet)


def write_records(scope, values):
    for (view, loss), val_ap in values.items():
        path = lp.run_dir(scope, view, loss) / "pilot.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {"val_ap": val_ap, "train_ap": val_ap, "best_epoch": 1, "epochs_run": 2})


@pytest.mark.parametrize("temporal_gain, structural_gain, passed, word", [
    (0.20, 0.05, 2, "Amendment 1"), (0.20, 0.049, 1, "no rerun follows"), (0.01, -0.10, 0, "stated limit")])
def test_summary_applies_the_registered_margin(tmp_path, temporal_gain, structural_gain, passed, word):
    write_records(tmp_path, {("temporal", "weighted"): 0.30, ("temporal", "unweighted"): 0.30 + temporal_gain,
                             ("structural", "weighted"): 0.60, ("structural", "unweighted"): 0.60 + structural_gain})
    summary = lp.summarize(tmp_path)
    assert sum(c["passed"] for c in summary["checks"].values()) == passed and word in summary["decision"]
    assert summary["checks"]["L1"]["gain"] == pytest.approx(temporal_gain)
    assert summary["scored_on"] == ["train", "val"] and summary["min_gain"] == 0.05
    assert json.loads((tmp_path / "summary.json").read_text())["decision"] == summary["decision"]


def test_summary_needs_all_four_runs(tmp_path):
    write_records(tmp_path, {("temporal", "weighted"): 0.3, ("temporal", "unweighted"): 0.4,
                             ("structural", "weighted"): 0.6})
    assert lp.status(tmp_path) == 3
    with pytest.raises(RuntimeError, match="Runs missing.*structural unweighted"):
        lp.summarize(tmp_path)
