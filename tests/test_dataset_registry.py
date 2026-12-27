"""Tests for the dataset registry and the multi-dataset consumers.

The load-bearing property is that adding IBM-AML did not disturb PaySim:
its published baseline features, feature order, vocabulary and cache paths
must be exactly what they were, or every committed Track A number becomes
unreproducible.
"""

import numpy as np
import pytest

from src import datasets
from src.baselines import feature_engineering as fe

# IBM-AML specs hash the processed caches (git-ignored, ~1.5 GiB, synced via HF). A machine
# without them skips these tests; a git worktree reads the main checkout's (tests/conftest.py).
IBM_DATA = datasets.DATA_ROOT / "data" / "processed" / "ibm_aml" / "split_config.json"
needs_ibm_data = pytest.mark.skipif(
    not IBM_DATA.is_file(),
    reason=f"no IBM-AML processed data at {IBM_DATA.parent}; pull it with scripts/sync_hf.py")


# ── Registry ─────────────────────────────────────────────────────────────────

def test_known_datasets():
    assert datasets.available() == ["ibm_aml", "paysim"]
    with pytest.raises(KeyError, match="Unknown dataset"):
        datasets.get("amlsim")


def test_paysim_spec_matches_the_paths_already_in_use():
    spec = datasets.get("paysim")
    assert spec.temporal_cache.name == "temporal"
    assert spec.semantic_dir.name == "preprocessing"
    assert spec.token_column == "token_string"
    assert spec.feature_dim == 12
    assert spec.feature_names[0] == "log_amount"
    assert len(spec.vocab) == 34


@needs_ibm_data
def test_ibm_spec_points_at_its_own_tree():
    spec = datasets.get("ibm_aml")
    assert spec.temporal_cache.name == "ibm_aml_temporal"
    assert spec.semantic_dir.name == "ibm_aml_semantic"
    assert spec.token_column == "tokens"
    # the two datasets must not share a results root, or runs overwrite
    assert spec.results_root != datasets.get("paysim").results_root


@needs_ibm_data
def test_ibm_positional_budget_covers_its_longest_sequence():
    """4 + 9*30 = 274 tokens; the budget must not silently truncate them."""
    assert datasets.get("ibm_aml").max_length >= 274
    assert datasets.get("ibm_aml").max_length % 8 == 0


def test_specs_are_cached_singletons():
    assert datasets.get("paysim") is datasets.get("paysim")


# ── PaySim must be untouched ─────────────────────────────────────────────────

# Names say what the statistic is computed on: these are taken over the
# STANDARDISED log amount, not over money.
PAYSIM_STRUCTURAL = [
    "txn_count", "pct_transfer", "max_drain_ratio", "scaled_amount_concentration",
    "txn_velocity", "mean_balance_delta_org", "mean_balance_delta_dest",
    "time_regularity_std", "scaled_amount_range", "last_drain_ratio",
]


def test_paysim_feature_names_are_unchanged():
    names = fe.get_feature_names("paysim")
    assert len(names) == 12 * 5 + 10 + 4 == 74
    assert names[:5] == ["log_amount_mean", "log_amount_std", "log_amount_min",
                         "log_amount_max", "log_amount_last"]
    assert names[60:70] == PAYSIM_STRUCTURAL
    assert names[-4:] == ["scaled_amount_skewness", "scaled_amount_kurtosis",
                          "scaled_amount_iqr", "scaled_amount_dispersion"]
    # the default argument must still be PaySim
    assert fe.get_feature_names() == names


def test_paysim_role_dimensions_match_the_previously_hardcoded_indices():
    """The B block used to index dims 0/7/8/5/6/10/11 directly. Resolving by
    name must land on exactly those, or published features shift meaning."""
    index = {name: i for i, name in enumerate(fe.feature_names_for("paysim"))}
    roles = fe.ROLE_FEATURES["paysim"]
    assert index[roles["amount"]] == 0
    assert index[roles["time_position"]] == 10
    assert index[roles["time_since_prev"]] == 11
    assert index["drain_ratio"] == 7
    assert index["type_is_transfer"] == 8
    assert index["balance_delta_org"] == 5
    assert index["balance_delta_dest"] == 6


def _sequences(n=40, max_txns=6, dims=12, seed=0):
    rng = np.random.default_rng(seed)
    sequences = rng.normal(size=(n, max_txns, dims)).astype(np.float32)
    lengths = rng.integers(1, max_txns + 1, size=n).astype(np.int64)
    for row, length in enumerate(lengths):
        sequences[row, length:] = 0.0
    return sequences, lengths


def test_paysim_aggregation_reproduces_the_original_hardcoded_computation():
    """Recompute the B block the old way and require an exact match."""
    sequences, lengths = _sequences()
    produced = fe._aggregate_sequences(sequences, lengths, "paysim")

    n = len(lengths)
    mask = np.arange(sequences.shape[1])[None, :] < lengths[:, None]
    masked = np.where(mask[:, :, None], sequences, np.nan)
    with np.errstate(all="ignore"):
        feat_mean = np.nanmean(masked, axis=1)
        feat_std = np.nanstd(masked, axis=1, ddof=0)
        feat_min = np.nanmin(masked, axis=1)
        feat_max = np.nanmax(masked, axis=1)
    last_idx = np.maximum(lengths - 1, 0)
    feat_last = sequences[np.arange(n), last_idx, :]

    has_txns = lengths > 0
    has_multi = lengths > 1
    expected = np.zeros((n, 10), dtype=np.float32)
    expected[:, 0] = lengths
    expected[has_txns, 1] = feat_mean[has_txns, 8]
    expected[has_txns, 2] = feat_max[has_txns, 7]
    abs_amounts = np.abs(np.where(mask, masked[:, :, 0], 0.0))
    expected[has_txns, 3] = (np.max(abs_amounts, axis=1)[has_txns]
                             / (np.sum(abs_amounts, axis=1)[has_txns] + 1e-8))
    span = sequences[np.arange(n), last_idx, 10] - sequences[:, 0, 10]
    expected[has_multi, 4] = lengths[has_multi] / (span[has_multi] + 1e-8)
    expected[~has_multi & has_txns, 4] = 1.0
    expected[has_txns, 5] = feat_mean[has_txns, 5]
    expected[has_txns, 6] = feat_mean[has_txns, 6]
    expected[has_multi, 7] = feat_std[has_multi, 11]
    expected[has_txns, 8] = feat_max[has_txns, 0] - feat_min[has_txns, 0]
    expected[has_txns, 9] = feat_last[has_txns, 7]

    expected = np.nan_to_num(expected, nan=0.0, posinf=0.0, neginf=0.0)
    assert np.allclose(produced[:, 60:70], expected, equal_nan=True)


# ── IBM-AML path ─────────────────────────────────────────────────────────────

@needs_ibm_data
def test_amount_statistics_are_named_for_the_scaled_quantity():
    """These are computed on standardised log amounts. The old names
    (amount_concentration, amount_cv) invited a financial reading that SHAP
    narration would have got wrong."""
    for dataset in ("paysim", "ibm_aml"):
        names = fe.get_feature_names(dataset)
        for stat in ("concentration", "range", "skewness", "kurtosis",
                     "iqr", "dispersion"):
            matches = [n for n in names if n.endswith(stat)]
            assert matches, stat
            assert all(n.startswith("scaled_amount_") for n in matches), matches
        assert "amount_cv" not in names
        assert "amount_concentration" not in names


@needs_ibm_data
def test_ibm_feature_names_have_no_paysim_leftovers():
    names = fe.get_feature_names("ibm_aml")
    structural = [n for n, _, _ in fe.STRUCTURAL_SPECS["ibm_aml"]]
    assert len(names) == 31 * 5 + 10 + 4
    assert names[31 * 5:31 * 5 + 10] == structural
    # balances and TRANSFER do not exist in this dataset
    assert not any("balance" in n or "drain" in n or "transfer" in n for n in names)


@needs_ibm_data
def test_ibm_aggregation_runs_at_the_right_width():
    spec = datasets.get("ibm_aml")
    sequences, lengths = _sequences(dims=spec.feature_dim)
    produced = fe._aggregate_sequences(sequences, lengths, "ibm_aml")
    assert produced.shape == (len(lengths), len(fe.get_feature_names("ibm_aml")))
    assert np.isfinite(produced).all()


@needs_ibm_data
def test_ibm_roles_resolve_to_real_features():
    names = fe.feature_names_for("ibm_aml")
    for role, feature in fe.ROLE_FEATURES["ibm_aml"].items():
        assert feature in names, role
    for _, kind, source in fe.STRUCTURAL_SPECS["ibm_aml"]:
        if source is not None:
            assert source in names, source


def test_unknown_structural_kind_is_rejected(monkeypatch):
    monkeypatch.setitem(fe.STRUCTURAL_SPECS, "paysim",
                        (("bogus", "not_a_kind", None),))
    sequences, lengths = _sequences()
    with pytest.raises(ValueError, match="Unknown structural feature kind"):
        fe._aggregate_sequences(sequences, lengths, "paysim")


# ── BERT vocabulary ──────────────────────────────────────────────────────────

@needs_ibm_data
def test_scratch_tokenizer_accepts_a_dataset_vocabulary():
    from src.semantic_encoder.models.bert_scratch_model import build_scratch_tokenizer

    ibm_vocab = datasets.get("ibm_aml").vocab
    tokenizer = build_scratch_tokenizer(ibm_vocab)
    # every IBM token must have its own id, not collapse to [UNK]
    unk = tokenizer.convert_tokens_to_ids("[UNK]")
    for token in ibm_vocab:
        assert tokenizer.convert_tokens_to_ids(token) != unk, token


def test_default_tokenizer_is_still_paysim():
    from src.semantic_encoder.models.bert_scratch_model import build_scratch_tokenizer

    default = build_scratch_tokenizer()
    unk = default.convert_tokens_to_ids("[UNK]")
    # a token unique to IBM-AML is unknown to the PaySim default
    assert default.convert_tokens_to_ids("BANK_CROSS") == unk
    assert default.convert_tokens_to_ids("TRANSFER") != unk
