"""Deterministic synthetic illiquid fixed-income bond dataset generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CREDIT_RATING_TIERS, SECTORS


_RATING_PROBS = np.array([0.10, 0.18, 0.28, 0.28, 0.16])
_RATING_CREDIT_SPREAD_BPS: dict[str, float] = {
    "AAA": 35.0,
    "AA": 60.0,
    "A": 105.0,
    "BBB": 180.0,
    "BB": 340.0,
}
_RATING_ILLIQ_BIAS: dict[str, float] = {
    "AAA": 0.15,
    "AA": 0.25,
    "A": 0.45,
    "BBB": 0.75,
    "BB": 1.25,
}


def _semi_annual_bond_price(
    coupon_rate_pct: np.ndarray,
    yield_pct: np.ndarray,
    maturity_years: np.ndarray,
) -> np.ndarray:
    """Compute semi-annual discounted clean bond price around par=100.0."""
    n_periods = np.maximum(1.0, np.round(2.0 * maturity_years))
    c_semi = coupon_rate_pct / 200.0
    r_semi = yield_pct / 200.0

    # Smooth limit when r_semi is near 0
    near_zero = np.abs(r_semi) < 1e-6
    safe_r = np.where(near_zero, 1e-6, r_semi)
    discount = np.power(1.0 + safe_r, -n_periods)
    annuity = np.where(near_zero, n_periods, (1.0 - discount) / safe_r)
    return 100.0 * (c_semi * annuity + discount)


def generate_bond_dataset(
    n_samples: int = 8000,
    n_issuers: int = 120,
    n_days: int = 180,
    start_date: str = "2025-01-02",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, realistic illiquid corporate bond pricing dataset.

    Models issuer-level latent credit quality, macro yield curve drift across dates,
    market microstructure illiquidity (staleness, trade frequency, bid-ask spread),
    and heteroscedastic pricing noise that scales with illiquidity, spread, and volatility.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if n_issuers <= 0:
        raise ValueError("n_issuers must be positive.")
    if n_days <= 0:
        raise ValueError("n_days must be positive.")

    rng = np.random.default_rng(seed)

    # Issuer-level persistent attributes
    issuer_ids = np.array([f"ISS-{i:03d}" for i in range(n_issuers)])
    issuer_ratings = rng.choice(CREDIT_RATING_TIERS, size=n_issuers, p=_RATING_PROBS)
    issuer_sectors = rng.choice(SECTORS, size=n_issuers)
    issuer_spread_alpha = rng.normal(0.0, 18.0, size=n_issuers)
    issuer_liq_offset = rng.normal(0.0, 0.25, size=n_issuers)

    # Macro benchmark yield curve factor across business/calendar days
    dates = pd.date_range(start=start_date, periods=n_days, freq="B")
    daily_rate_walk = np.cumsum(rng.normal(0.0, 0.025, size=len(dates)))
    base_short_rate = 3.6 + np.clip(daily_rate_walk, -0.8, 0.8)

    # Assign each observation to an issuer, a bond per issuer, and an observation date
    issuer_idx = rng.integers(0, n_issuers, size=n_samples)
    bond_sub_idx = rng.integers(1, 6, size=n_samples)
    date_idx = rng.integers(0, len(dates), size=n_samples)

    instrument_id = [
        f"BOND-{issuer_idx[i]:03d}-{bond_sub_idx[i]:02d}" for i in range(n_samples)
    ]
    issuer_id = issuer_ids[issuer_idx]
    as_of_date = dates[date_idx]
    credit_rating_tier = issuer_ratings[issuer_idx]
    sector = issuer_sectors[issuer_idx]

    # Bond-level contractual features
    maturity_years = np.round(rng.uniform(0.5, 25.0, size=n_samples), 3)
    benchmark_yield = np.round(
        np.clip(
            base_short_rate[date_idx]
            + 0.35 * np.log1p(maturity_years)
            + rng.normal(0.0, 0.08, size=n_samples),
            0.5,
            12.0,
        ),
        4,
    )

    rating_spreads = np.array([_RATING_CREDIT_SPREAD_BPS[r] for r in credit_rating_tier])
    credit_spread_bps = np.clip(
        rating_spreads + issuer_spread_alpha[issuer_idx] + rng.normal(0.0, 12.0, size=n_samples),
        10.0,
        800.0,
    )

    coupon_rate = np.round(
        np.clip(
            benchmark_yield
            + (credit_spread_bps / 100.0) * 0.85
            + rng.normal(0.0, 0.75, size=n_samples),
            0.5,
            14.0,
        ),
        4,
    )

    # Microstructure illiquidity features driven by rating, maturity, and issuer liquidity
    illiq_bias = np.array([_RATING_ILLIQ_BIAS[r] for r in credit_rating_tier])
    latent_illiq = np.clip(
        0.85 * illiq_bias
        + 0.04 * maturity_years
        + issuer_liq_offset[issuer_idx]
        + rng.normal(0.0, 0.55, size=n_samples),
        0.05,
        3.5,
    )

    days_since_last_trade = np.round(
        np.clip(rng.exponential(scale=26.0 * latent_illiq, size=n_samples), 0.0, 365.0),
        1,
    )
    expected_trades = np.clip(35.0 * np.exp(-1.15 * latent_illiq), 0.1, 80.0)
    trade_count_30d = rng.poisson(lam=expected_trades).astype(float)

    bid_ask_spread_bps = np.round(
        np.clip(
            6.0
            + 48.0 * latent_illiq
            + 0.45 * days_since_last_trade
            + rng.gamma(shape=2.0, scale=8.0, size=n_samples),
            2.0,
            600.0,
        ),
        2,
    )

    realized_vol_bps = np.round(
        np.clip(
            20.0
            + 2.8 * maturity_years
            + 0.22 * credit_spread_bps
            + 18.0 * latent_illiq
            + rng.normal(0.0, 12.0, size=n_samples),
            10.0,
            600.0,
        ),
        2,
    )

    # Derived bounded liquidity_score in [0, 1] (lower = less liquid)
    raw_liquidity = (
        0.40 * np.exp(-days_since_last_trade / 25.0)
        + 0.30 * (1.0 - np.exp(-trade_count_30d / 14.0))
        + 0.30 * np.exp(-bid_ask_spread_bps / 65.0)
    )
    liquidity_score = np.round(np.clip(raw_liquidity, 0.02, 0.99), 4)

    # Fair valuation + liquidity discount + heteroscedastic price noise
    illiq_spread_bps = (1.0 - liquidity_score) * 145.0 + 0.40 * bid_ask_spread_bps
    total_yield_pct = benchmark_yield + (credit_spread_bps + illiq_spread_bps) / 100.0

    fair_price = _semi_annual_bond_price(coupon_rate, total_yield_pct, maturity_years)

    # Heteroscedastic dispersion grows with illiquidity, spread, and realized volatility
    noise_sigma = (
        0.15
        + 1.90 * np.square(1.0 - liquidity_score)
        + 0.0055 * bid_ask_spread_bps
        + 0.0060 * realized_vol_bps * np.sqrt(np.minimum(maturity_years, 12.0) / 6.0)
    )
    clean_price = np.round(
        np.clip(fair_price + rng.normal(0.0, noise_sigma), 15.0, 220.0),
        4,
    )

    df = pd.DataFrame(
        {
            "instrument_id": instrument_id,
            "issuer_id": issuer_id,
            "as_of_date": as_of_date,
            "maturity_years": maturity_years,
            "coupon_rate": coupon_rate,
            "credit_rating_tier": credit_rating_tier,
            "sector": sector,
            "days_since_last_trade": days_since_last_trade,
            "trade_count_30d": trade_count_30d,
            "bid_ask_spread_bps": bid_ask_spread_bps,
            "benchmark_yield": benchmark_yield,
            "realized_vol_bps": realized_vol_bps,
            "liquidity_score": liquidity_score,
            "clean_price": clean_price,
        }
    )

    # Sort deterministically by date, issuer, instrument for reproducibility
    return df.sort_values(
        ["as_of_date", "issuer_id", "instrument_id"], kind="mergesort"
    ).reset_index(drop=True)
