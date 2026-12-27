"""SAML-D baselines on tiny inputs: feature sets, the count score, float64 scores, the torch guard."""
import json

import numpy as np
import pandas as pd
import pytest

from saml_d_synthetic import make_inputs
from src.saml_d import baselines as bl


@pytest.fixture(scope="module")
def inputs_dir(tmp_path_factory):
    return make_inputs(tmp_path_factory.mktemp("saml_d_bl"))[2]


def test_feature_sets_are_disjoint_where_registered(inputs_dir):
    parts, cols, _ = bl.load(inputs_dir)
    assert not any(c.startswith(("hop_", "w30_")) for c in cols["own"])
    assert all(c.startswith("w30_") for c in cols["w30"])
    assert set(cols["own"]) < set(cols["hop"]) and any(c.startswith("hop_") for c in cols["hop"])
    assert not any("typology" in c for c in cols["hop"] + cols["w30"])


def test_run_writes_every_model_and_count_is_the_event_count(inputs_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(bl, "GRID", {"max_depth": (3,), "learning_rate": (0.1,), "min_child_weight": (1,)})
    monkeypatch.setattr(bl, "XGB_FIXED", {**bl.XGB_FIXED, "n_estimators": 20, "early_stopping_rounds": 5, "n_jobs": 1})
    bl.run(inputs=inputs_dir, scope=tmp_path, allow_torch=True, seeds=(42,))
    out = tmp_path / "baselines"
    assert json.loads((out / "xgb_grid.json").read_text())["chosen"] == {"max_depth": 3, "learning_rate": 0.1,
                                                                         "min_child_weight": 1}
    agg = pd.read_parquet(inputs_dir / "aggregates.parquet")
    for name in bl.MODELS:
        pred = np.load(out / name / "seed_42" / "predictions.npz")
        assert pred["test_scores"].dtype == np.float64
        metrics = json.loads((out / name / "seed_42" / "metrics.json").read_text())
        assert set(metrics) >= {"val", "test"}
    count = np.load(out / "count_n" / "seed_42" / "predictions.npz")
    val = agg[agg.split == "val"]
    assert np.array_equal(count["val_scores"], val["n"].to_numpy(np.float64))
    assert np.array_equal(count["val_account_ids"], val["sample_id"].to_numpy())


def test_baselines_refuse_a_process_that_imported_torch():
    import sys
    import torch  # noqa: F401
    assert "torch" in sys.modules
    with pytest.raises(RuntimeError, match="without torch"):
        bl.require_torch_free()
