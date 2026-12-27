"""Tests for currency conversion.

The load-bearing claim is that IBM-AML's generator used fixed rates, so a table
derived from the train window is exact rather than approximate — measured at a
median coefficient of variation of 0.000481 across 89 real currency pairs.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.ibm_aml import fx

# True rates used to synthesise the fixture, expressed per US Dollar.
TRUE = {"US Dollar": 1.0, "Euro": 1.17, "Yen": 0.0095, "Bitcoin": 27000.0,
        "Ruble": 0.0129}


def _txns(seed: int = 0, noise: float = 0.0) -> pd.DataFrame:
    """Cross-currency transactions with exact (or slightly noisy) conversion.

    Bitcoin only ever trades against Euro, so the reference table can only
    reach it by chaining through Euro.
    """
    rng = np.random.default_rng(seed)
    rows = []
    pairs = [("US Dollar", "Euro"), ("Euro", "US Dollar"),
             ("US Dollar", "Yen"), ("Yen", "US Dollar"),
             ("US Dollar", "Ruble"), ("Euro", "Bitcoin"), ("Bitcoin", "Euro")]
    for src, dst in pairs:
        for _ in range(60):
            paid = float(rng.uniform(100, 10_000))
            rate = TRUE[src] / TRUE[dst]
            received = paid * rate * (1.0 + rng.normal(0, noise) if noise else 1.0)
            rows.append((src, dst, paid, received))
    # plus same-currency traffic, which carries no rate information
    for _ in range(200):
        paid = float(rng.uniform(10, 5000))
        rows.append(("US Dollar", "US Dollar", paid, paid))
    return pd.DataFrame(rows, columns=["curr_paid", "curr_recv", "amt_paid", "amt_recv"])


def test_rates_are_recovered_from_cross_currency_rows():
    rates = fx.derive_rates(_txns(), reference="US Dollar")
    assert set(rates) == set(TRUE)
    for currency, expected in TRUE.items():
        assert rates[currency] == pytest.approx(expected, rel=1e-6), currency


def test_reference_currency_is_unity():
    assert fx.derive_rates(_txns())["US Dollar"] == 1.0


def test_rate_is_chained_through_an_intermediate_currency():
    """Bitcoin never trades against the reference directly; it must be reached
    via Euro."""
    pairs = fx.pair_rates(_txns())
    assert ("Bitcoin", "US Dollar") not in pairs
    assert ("US Dollar", "Bitcoin") not in pairs
    assert fx.derive_rates(_txns())["Bitcoin"] == pytest.approx(TRUE["Bitcoin"], rel=1e-6)


def test_unreachable_currency_is_an_error():
    df = _txns()
    orphan = pd.DataFrame({"curr_paid": ["Shekel"] * 30, "curr_recv": ["Shekel"] * 30,
                           "amt_paid": [10.0] * 30, "amt_recv": [10.0] * 30})
    with pytest.raises(ValueError, match="No conversion path"):
        fx.derive_rates(pd.concat([df, orphan], ignore_index=True))


def test_missing_reference_currency_is_an_error():
    with pytest.raises(ValueError, match="does not appear"):
        fx.derive_rates(_txns(), reference="Galactic Credit")


def test_rate_quality_reports_near_zero_dispersion_for_fixed_rates():
    exact = fx.rate_quality(_txns())
    assert (exact["cv"].fillna(0) < 1e-9).all()
    noisy = fx.rate_quality(_txns(noise=0.05))
    assert noisy["cv"].median() > 1e-3


def test_conversion_puts_every_currency_on_one_scale():
    rates = fx.derive_rates(_txns())
    df = pd.DataFrame({
        "curr_paid": ["US Dollar", "Yen", "Bitcoin"],
        "amt_paid": [100.0, 100.0 / TRUE["Yen"], 100.0 / TRUE["Bitcoin"]],
    })
    converted = fx.to_reference(df, rates)
    assert converted == pytest.approx([100.0, 100.0, 100.0], rel=1e-6)


def test_unknown_currency_is_rejected_rather_than_passed_through():
    rates = fx.derive_rates(_txns())
    df = pd.DataFrame({"curr_paid": ["Dogecoin"], "amt_paid": [1.0]})
    with pytest.raises(ValueError, match="No FX rate"):
        fx.to_reference(df, rates)


def test_inconsistent_pairs_are_averaged_not_inherited_from_one_path():
    """Regression: with a breadth-first chain, a single mildly wrong pair on the
    chosen path propagated its full error. IBM-AML's generator is not perfectly
    transitive — direct Yuan->Bitcoin disagrees with Yuan->USD->Bitcoin by 7.9%
    — so the solve must spread the residual rather than inherit one path's.
    """
    df = _txns(seed=3)
    # corrupt the direct Euro->Bitcoin pair by 20%, leaving USD->Euro intact
    corrupt = df["curr_paid"].eq("Euro") & df["curr_recv"].eq("Bitcoin")
    df.loc[corrupt, "amt_recv"] *= 1.20

    rates = fx.derive_rates(df)
    # Following the corrupted Euro->Bitcoin pair alone gives 22,500; following
    # the intact Bitcoin->Euro pair alone gives 27,000. The solve must land
    # strictly between them — evidence blended, not one path inherited.
    naive = TRUE["Bitcoin"] / 1.20
    assert naive < rates["Bitcoin"] < TRUE["Bitcoin"]
    assert not np.isclose(rates["Bitcoin"], naive, rtol=1e-3)
    assert not np.isclose(rates["Bitcoin"], TRUE["Bitcoin"], rtol=1e-3)
    # heavily-observed, uncorrupted currencies stay pinned
    assert rates["Euro"] == pytest.approx(TRUE["Euro"], rel=1e-6)
    assert rates["US Dollar"] == 1.0


def test_pairs_below_the_observation_floor_are_ignored():
    df = _txns()
    rare = pd.DataFrame({"curr_paid": ["Euro"] * 3, "curr_recv": ["Yen"] * 3,
                         "amt_paid": [100.0] * 3, "amt_recv": [1.0] * 3})
    with_rare = pd.concat([df, rare], ignore_index=True)
    rates = fx.derive_rates(with_rare, min_observations=20)
    # the 3-observation nonsense pair must not move Yen
    assert rates["Yen"] == pytest.approx(TRUE["Yen"], rel=1e-6)


def test_rates_round_trip_through_disk(tmp_path):
    rates = fx.derive_rates(_txns())
    path = tmp_path / "fx_rates.json"
    fx.save_rates(rates, path)
    assert json.loads(path.read_text())["reference"] == "US Dollar"
    assert fx.load_rates(path) == rates


def test_identity_rates_only_when_there_is_genuinely_one_currency():
    """Regression: the fallback fired whenever no CONVERSION rows existed, which
    is also true when USD->USD, EUR->EUR and JPY->JPY coexist. It then declared
    a yen worth a dollar."""
    from src.ibm_aml.preprocessing import add_reference_amounts

    def frame(pairs):
        return pd.DataFrame({
            "curr_paid": [p for p, _ in pairs], "curr_recv": [r for _, r in pairs],
            "amt_paid": [10.0] * len(pairs), "amt_recv": [10.0] * len(pairs),
            "t": [0] * len(pairs)})

    single = frame([("US Dollar", "US Dollar")] * 5)
    out, rates = add_reference_amounts(single, train_boundary=10)
    assert rates == {"US Dollar": 1.0}
    assert (out["amt_usd"] == 10.0).all()

    # several currencies but nothing converting between them -> must refuse
    mixed = frame([("US Dollar", "US Dollar"), ("Euro", "Euro"), ("Yen", "Yen")])
    with pytest.raises(ValueError, match="no cross-currency transactions"):
        add_reference_amounts(mixed, train_boundary=10)
