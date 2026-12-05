"""Core mathematical, conformal, leakage, and determinism invariant tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig, PipelineConfig
from src.data.generator import generate_bond_dataset
from src.data.splits import split_dataset, verify_no_leakage
from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def fitted_pipeline_result():
    """Run deterministic pipeline once for shared invariant verification."""
    cfg = PipelineConfig(seed=42)
    return run_pipeline(config=cfg, save_sample_csv=False)


def test_interval_ordering_and_finiteness(fitted_pipeline_result) -> None:
    """Every prediction must be finite and satisfy lower_bound <= point <= upper_bound."""
    preds = fitted_pipeline_result.test_predictions
    assert np.all(np.isfinite(preds.point_estimate))
    assert np.all(np.isfinite(preds.lower_bound))
    assert np.all(np.isfinite(preds.upper_bound))
    assert np.all(preds.lower_bound <= preds.point_estimate)
    assert np.all(preds.point_estimate <= preds.upper_bound)
    assert np.all(preds.width >= 0.0)


def test_empirical_coverage_target(fitted_pipeline_result) -> None:
    """Empirical coverage on calibrated out-of-sample test split must meet target."""
    ev = fitted_pipeline_result.evaluation
    # Finite-sample tolerance around 90% nominal target
    assert ev.empirical_coverage >= ev.target_coverage - 0.04
    assert ev.empirical_coverage <= 0.99

    # Each liquidity bucket should maintain reasonable conditional coverage
    for group in ev.liquidity_group_metrics:
        if group.count >= 25:
            assert group.empirical_coverage >= ev.target_coverage - 0.08


def test_liquidity_monotonic_uncertainty(fitted_pipeline_result) -> None:
    """Less liquid / wider-spread / higher-vol regimes must yield wider or equal intervals."""
    system = fitted_pipeline_result.system

    # 1. Group-wise average width on test split: illiquid >= semi_liquid >= liquid
    by_group = {g.group: g.mean_interval_width for g in fitted_pipeline_result.evaluation.liquidity_group_metrics}
    assert by_group["illiquid"] >= by_group["semi_liquid"]
    assert by_group["semi_liquid"] >= by_group["liquid"]

    # 2. Controlled sweep over liquidity_score (0.95 down to 0.05)
    base_row = {
        "instrument_id": "SWEEP-001",
        "issuer_id": "ISS-SWEEP",
        "as_of_date": "2025-09-01",
        "maturity_years": 7.0,
        "coupon_rate": 5.5,
        "credit_rating_tier": "BBB",
        "sector": "Industrials",
        "days_since_last_trade": 15.0,
        "trade_count_30d": 10.0,
        "bid_ask_spread_bps": 65.0,
        "benchmark_yield": 4.0,
        "realized_vol_bps": 90.0,
        "liquidity_score": 0.95,
    }
    liq_scores = np.linspace(0.95, 0.05, 19)
    liq_df = pd.DataFrame([{**base_row, "liquidity_score": float(s)} for s in liq_scores])
    liq_widths = system.predict(liq_df).width
    assert np.all(np.diff(liq_widths) >= -1e-12)

    # 3. Controlled sweep over bid_ask_spread_bps (5 -> 500 bps)
    spreads = np.linspace(5.0, 500.0, 20)
    spread_df = pd.DataFrame([{**base_row, "bid_ask_spread_bps": float(sp)} for sp in spreads])
    spread_widths = system.predict(spread_df).width
    assert np.all(np.diff(spread_widths) >= -1e-12)

    # 4. Controlled sweep over realized_vol_bps (10 -> 450 bps)
    vols = np.linspace(10.0, 450.0, 20)
    vol_df = pd.DataFrame([{**base_row, "realized_vol_bps": float(v)} for v in vols])
    vol_widths = system.predict(vol_df).width
    assert np.all(np.diff(vol_widths) >= -1e-12)


def test_zero_leakage_invariant() -> None:
    """Train, calibration, and test splits must respect strict temporal and issuer boundaries."""
    df = generate_bond_dataset(n_samples=3000, n_issuers=60, n_days=90, seed=7)

    # Default joint temporal + issuer-grouped split
    joint = split_dataset(df, mode="temporal_and_grouped", seed=7)
    verify_no_leakage(joint)
    assert joint.train["as_of_date"].max() < joint.calibration["as_of_date"].min()
    assert joint.calibration["as_of_date"].max() < joint.test["as_of_date"].min()
    assert set(joint.train["issuer_id"]).isdisjoint(set(joint.calibration["issuer_id"]))
    assert set(joint.train["issuer_id"]).isdisjoint(set(joint.test["issuer_id"]))
    assert set(joint.calibration["issuer_id"]).isdisjoint(set(joint.test["issuer_id"]))

    # Pure temporal mode
    temporal = split_dataset(df, mode="temporal", seed=7)
    verify_no_leakage(temporal)

    # Pure issuer-grouped mode
    grouped = split_dataset(df, mode="grouped", seed=7)
    verify_no_leakage(grouped)


def test_determinism_invariant() -> None:
    """Repeated runs with the same seed must produce identical predictions and intervals."""
    data_cfg = DataConfig(n_samples=4000, n_issuers=80, n_days=120)
    cfg1 = PipelineConfig(seed=123, data=data_cfg)
    cfg2 = PipelineConfig(seed=123, data=data_cfg)
    res1 = run_pipeline(config=cfg1, save_sample_csv=False)
    res2 = run_pipeline(config=cfg2, save_sample_csv=False)

    pd.testing.assert_frame_equal(res1.dataset, res2.dataset)
    np.testing.assert_array_equal(
        res1.test_predictions.point_estimate, res2.test_predictions.point_estimate
    )
    np.testing.assert_array_equal(
        res1.test_predictions.lower_bound, res2.test_predictions.lower_bound
    )
    np.testing.assert_array_equal(
        res1.test_predictions.upper_bound, res2.test_predictions.upper_bound
    )
