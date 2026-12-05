"""Adversarial, boundary, malformed-input, and stress-load tests."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from src.config import PipelineConfig
from src.data.schema import SchemaValidationError, validate_inputs
from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def system():
    """Fitted valuation & calibration system for adversarial probing."""
    res = run_pipeline(config=PipelineConfig(seed=42), save_sample_csv=False)
    return res.system


def _make_record(**overrides) -> dict[str, object]:
    base = {
        "instrument_id": "ADV-BOND-001",
        "issuer_id": "ISS-UNSEEN-999",
        "as_of_date": "2025-11-15",
        "maturity_years": 6.0,
        "coupon_rate": 5.25,
        "credit_rating_tier": "BBB",
        "sector": "Financials",
        "days_since_last_trade": 10.0,
        "trade_count_30d": 12.0,
        "bid_ask_spread_bps": 45.0,
        "benchmark_yield": 4.1,
        "realized_vol_bps": 75.0,
        "liquidity_score": 0.55,
    }
    base.update(overrides)
    return base


def _assert_valid_prediction(pred) -> None:
    assert np.all(np.isfinite(pred.point_estimate))
    assert np.all(np.isfinite(pred.lower_bound))
    assert np.all(np.isfinite(pred.upper_bound))
    assert np.all(pred.lower_bound <= pred.point_estimate)
    assert np.all(pred.point_estimate <= pred.upper_bound)


def test_extreme_spreads(system) -> None:
    """Extreme bid-ask spreads must stay finite and widen uncertainty vs normal spreads."""
    df = pd.DataFrame(
        [
            _make_record(bid_ask_spread_bps=5.0, liquidity_score=0.90),
            _make_record(bid_ask_spread_bps=1500.0, liquidity_score=0.05),
            _make_record(bid_ask_spread_bps=4900.0, liquidity_score=0.01),
        ]
    )
    preds = system.predict(df, strict=True)
    _assert_valid_prediction(preds)
    assert preds.width[2] >= preds.width[1] >= preds.width[0]


def test_extreme_maturities(system) -> None:
    """Near-zero and ultra-long maturities must produce finite, well-ordered intervals."""
    df = pd.DataFrame(
        [
            _make_record(maturity_years=0.01),
            _make_record(maturity_years=0.10),
            _make_record(maturity_years=50.0),
            _make_record(maturity_years=99.0),
        ]
    )
    preds = system.predict(df, strict=True)
    _assert_valid_prediction(preds)


def test_stale_trades_and_zero_volume(system) -> None:
    """Stale instruments with zero recent trades must widen intervals vs active bonds."""
    df = pd.DataFrame(
        [
            _make_record(days_since_last_trade=0.0, trade_count_30d=60.0, liquidity_score=0.92),
            _make_record(days_since_last_trade=365.0, trade_count_30d=0.0, liquidity_score=0.05),
            _make_record(days_since_last_trade=2500.0, trade_count_30d=0.0, liquidity_score=0.01),
        ]
    )
    preds = system.predict(df, strict=True)
    _assert_valid_prediction(preds)
    assert preds.width[2] >= preds.width[1] > preds.width[0]


def test_unseen_issuers_and_unknown_sector_sanitized(system) -> None:
    """Unseen issuer IDs and degraded unknown sectors must work cleanly."""
    strict_df = pd.DataFrame([_make_record(issuer_id="BRAND-NEW-ISSUER-X")])
    _assert_valid_prediction(system.predict(strict_df, strict=True))

    unseen_sector_df = pd.DataFrame([_make_record(sector="Aerospace")])
    with pytest.raises(SchemaValidationError):
        validate_inputs(unseen_sector_df, require_target=False)

    sanitized_pred = system.predict(unseen_sector_df, strict=False)
    _assert_valid_prediction(sanitized_pred)


def test_missing_nan_inf_and_invalid_inputs_rejected_or_sanitized(system) -> None:
    """Strict mode must reject NaN/Inf/missing/out-of-range; sanitize mode must prevent leaks."""
    nan_df = pd.DataFrame([_make_record(coupon_rate=np.nan)])
    inf_df = pd.DataFrame([_make_record(bid_ask_spread_bps=np.inf)])
    neg_mat_df = pd.DataFrame([_make_record(maturity_years=-1.0)])
    bad_liq_df = pd.DataFrame([_make_record(liquidity_score=1.4)])
    bad_rating_df = pd.DataFrame([_make_record(credit_rating_tier="CCC")])
    missing_col_df = pd.DataFrame([_make_record()]).drop(columns=["benchmark_yield"])

    for bad_df in (nan_df, inf_df, neg_mat_df, bad_liq_df, bad_rating_df, missing_col_df):
        with pytest.raises(SchemaValidationError):
            system.predict(bad_df, strict=True)

    # Safe sanitization mode handles NaN, Inf, and out-of-range inputs without NaN/Inf leakage
    for recoverable_df in (nan_df, inf_df, neg_mat_df, bad_liq_df, bad_rating_df):
        pred = system.predict(recoverable_df, strict=False)
        _assert_valid_prediction(pred)


def test_batch_stress_load(system) -> None:
    """Large batch inference (10,000 rows) must remain fast, finite, and ordered."""
    rng = np.random.default_rng(999)
    n_rows = 10_000
    stress_df = pd.DataFrame(
        {
            "instrument_id": [f"STRESS-{i:05d}" for i in range(n_rows)],
            "issuer_id": [f"ISS-STRESS-{i % 250:03d}" for i in range(n_rows)],
            "as_of_date": ["2025-12-01"] * n_rows,
            "maturity_years": rng.uniform(0.1, 40.0, size=n_rows),
            "coupon_rate": rng.uniform(0.5, 12.0, size=n_rows),
            "credit_rating_tier": rng.choice(["AAA", "AA", "A", "BBB", "BB"], size=n_rows),
            "sector": rng.choice(
                ["Financials", "Industrials", "Utilities", "Energy", "Technology", "Healthcare"],
                size=n_rows,
            ),
            "days_since_last_trade": rng.uniform(0.0, 500.0, size=n_rows),
            "trade_count_30d": rng.integers(0, 100, size=n_rows).astype(float),
            "bid_ask_spread_bps": rng.uniform(2.0, 800.0, size=n_rows),
            "benchmark_yield": rng.uniform(1.0, 8.0, size=n_rows),
            "realized_vol_bps": rng.uniform(10.0, 600.0, size=n_rows),
            "liquidity_score": rng.uniform(0.01, 0.99, size=n_rows),
        }
    )

    t0 = time.perf_counter()
    preds = system.predict(stress_df, strict=True)
    elapsed = time.perf_counter() - t0

    assert len(preds.point_estimate) == n_rows
    _assert_valid_prediction(preds)
    assert elapsed < 10.0
