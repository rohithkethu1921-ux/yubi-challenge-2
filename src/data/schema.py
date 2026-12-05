"""Strict input schema and range validation for illiquid fixed-income data.

Units convention:
- maturity_years: years in (0, 100]
- coupon_rate: percentage points in [0, 30] (e.g., 5.25 means 5.25%)
- benchmark_yield: percentage points in [-2, 30]
- bid_ask_spread_bps / realized_vol_bps: basis points in [0, 5000]
- days_since_last_trade: non-negative days in [0, 3650]
- trade_count_30d: non-negative count in [0, 100000]
- liquidity_score: bounded score in [0, 1] (lower = less liquid)
- clean_price: percentage of par in [1, 300] (par = 100.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    CREDIT_RATING_TIERS,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    LIQUIDITY_BUCKET_EDGES,
    LIQUIDITY_BUCKETS,
    NUMERIC_FEATURES,
    SECTORS,
    TARGET_COLUMN,
)


class SchemaValidationError(ValueError):
    """Raised when input bond records violate schema, finiteness, or domain bounds."""


@dataclass(frozen=True)
class NumericBound:
    """Inclusive or lower-exclusive numeric range constraint."""

    low: float
    high: float
    low_inclusive: bool = True
    default_fallback: float = 0.0


NUMERIC_BOUNDS: dict[str, NumericBound] = {
    "maturity_years": NumericBound(low=0.0, high=100.0, low_inclusive=False, default_fallback=5.0),
    "coupon_rate": NumericBound(low=0.0, high=30.0, low_inclusive=True, default_fallback=5.0),
    "days_since_last_trade": NumericBound(low=0.0, high=3650.0, low_inclusive=True, default_fallback=30.0),
    "trade_count_30d": NumericBound(low=0.0, high=100000.0, low_inclusive=True, default_fallback=5.0),
    "bid_ask_spread_bps": NumericBound(low=0.0, high=5000.0, low_inclusive=True, default_fallback=50.0),
    "benchmark_yield": NumericBound(low=-2.0, high=30.0, low_inclusive=True, default_fallback=4.0),
    "realized_vol_bps": NumericBound(low=0.0, high=5000.0, low_inclusive=True, default_fallback=80.0),
    "liquidity_score": NumericBound(low=0.0, high=1.0, low_inclusive=True, default_fallback=0.5),
}

TARGET_BOUND = NumericBound(low=1.0, high=300.0, low_inclusive=True, default_fallback=100.0)

CATEGORICAL_DOMAINS: dict[str, tuple[str, ...]] = {
    "credit_rating_tier": CREDIT_RATING_TIERS,
    "sector": SECTORS,
}


def assign_liquidity_bucket(liquidity_scores: pd.Series | np.ndarray) -> pd.Series:
    """Map bounded liquidity_score values in [0, 1] to discrete liquidity regimes."""
    scores = np.asarray(liquidity_scores, dtype=float)
    clipped = np.clip(scores, 0.0, 1.0)
    buckets = pd.cut(
        clipped,
        bins=list(LIQUIDITY_BUCKET_EDGES),
        labels=list(LIQUIDITY_BUCKETS),
        include_lowest=True,
        right=False,
    )
    return pd.Series(buckets.astype(str))


def compute_fallback_stats(df: pd.DataFrame) -> dict[str, float]:
    """Compute deterministic training medians for safe inference sanitization."""
    stats: dict[str, float] = {}
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            median_val = float(series.median()) if series.notna().any() else NUMERIC_BOUNDS[col].default_fallback
            stats[col] = median_val
        else:
            stats[col] = NUMERIC_BOUNDS[col].default_fallback
    return stats


def _validate_structure(df: pd.DataFrame, require_target: bool, allow_empty: bool) -> list[str]:
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(f"Expected pandas.DataFrame, got {type(df).__name__}.")
    if not allow_empty and len(df) == 0:
        raise SchemaValidationError("Input DataFrame must not be empty.")
    required = list(FEATURE_COLUMNS) + ([TARGET_COLUMN] if require_target else [])
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise SchemaValidationError(f"Missing required columns: {missing_cols}.")
    return required


def validate_inputs(
    df: pd.DataFrame,
    require_target: bool = True,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Strictly validate schema, finiteness, categorical domains, and numeric ranges.

    Returns a clean copy with parsed numeric dtypes and normalized string columns.
    Raises SchemaValidationError on any malformed, missing, NaN/Inf, or out-of-range field.
    """
    _validate_structure(df, require_target=require_target, allow_empty=allow_empty)
    out = df.copy()

    # Validate non-empty identifier strings
    for id_col in ("instrument_id", "issuer_id"):
        if out[id_col].isna().any():
            raise SchemaValidationError(f"Column '{id_col}' contains null values.")
        out[id_col] = out[id_col].astype(str).str.strip()
        if (out[id_col] == "").any() or (out[id_col].str.lower() == "nan").any():
            raise SchemaValidationError(f"Column '{id_col}' contains empty or invalid identifiers.")

    # Validate as_of_date
    parsed_dates = pd.to_datetime(out["as_of_date"], errors="coerce")
    if parsed_dates.isna().any():
        bad_count = int(parsed_dates.isna().sum())
        raise SchemaValidationError(f"Column 'as_of_date' contains {bad_count} unparseable or null dates.")
    out["as_of_date"] = parsed_dates

    # Validate categorical domains
    for cat_col, valid_values in CATEGORICAL_DOMAINS.items():
        if out[cat_col].isna().any():
            raise SchemaValidationError(f"Column '{cat_col}' contains null values.")
        out[cat_col] = out[cat_col].astype(str).str.strip()
        invalid_mask = ~out[cat_col].isin(valid_values)
        if invalid_mask.any():
            bad_vals = sorted(out.loc[invalid_mask, cat_col].unique().tolist())
            raise SchemaValidationError(
                f"Column '{cat_col}' contains invalid values {bad_vals}; allowed: {list(valid_values)}."
            )

    # Validate numeric features & optional target
    bounds_to_check: dict[str, NumericBound] = dict(NUMERIC_BOUNDS)
    if require_target:
        bounds_to_check[TARGET_COLUMN] = TARGET_BOUND

    for col, bound in bounds_to_check.items():
        coerced = pd.to_numeric(out[col], errors="coerce")
        if coerced.isna().any():
            bad_count = int(coerced.isna().sum())
            raise SchemaValidationError(f"Column '{col}' contains {bad_count} missing or non-numeric values.")
        arr = coerced.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise SchemaValidationError(f"Column '{col}' contains NaN or Inf values.")
        low_ok = arr >= bound.low if bound.low_inclusive else arr > bound.low
        high_ok = arr <= bound.high
        if not np.all(low_ok & high_ok):
            min_v = float(np.min(arr))
            max_v = float(np.max(arr))
            op = ">=" if bound.low_inclusive else ">"
            raise SchemaValidationError(
                f"Column '{col}' out of range ({op} {bound.low} and <= {bound.high}); "
                f"observed min={min_v:.6g}, max={max_v:.6g}."
            )
        out[col] = arr

    return out


def sanitize_inputs(
    df: pd.DataFrame,
    fallback_stats: Mapping[str, float] | None = None,
    require_target: bool = False,
) -> pd.DataFrame:
    """Cleanly sanitize inference inputs by imputing NaN/Inf and clipping bounds.

    This defensive mode prevents NaN/Inf leakage under adversarial or degraded feeds
    while preserving valid records unchanged. Structural column presence is still required.
    """
    _validate_structure(df, require_target=require_target, allow_empty=False)
    out = df.copy()
    stats = dict(fallback_stats) if fallback_stats is not None else {}

    for id_col, default_prefix in (("instrument_id", "UNKNOWN_INST"), ("issuer_id", "UNKNOWN_ISS")):
        series = out[id_col].fillna(default_prefix).astype(str).str.strip()
        series = series.replace({"": default_prefix, "nan": default_prefix, "None": default_prefix})
        out[id_col] = series

    parsed_dates = pd.to_datetime(out["as_of_date"], errors="coerce")
    if parsed_dates.isna().all():
        out["as_of_date"] = pd.Timestamp("2025-01-02")
    elif parsed_dates.isna().any():
        out["as_of_date"] = parsed_dates.fillna(parsed_dates.dropna().iloc[0])
    else:
        out["as_of_date"] = parsed_dates

    # Fallback unknown/missing rating tier to BBB (median IG tier), sector to Industrials
    default_cats = {"credit_rating_tier": "BBB", "sector": "Industrials"}
    for cat_col, valid_values in CATEGORICAL_DOMAINS.items():
        series = out[cat_col].fillna(default_cats[cat_col]).astype(str).str.strip()
        series = series.where(series.isin(valid_values), default_cats[cat_col])
        out[cat_col] = series

    bounds_to_clean: dict[str, NumericBound] = dict(NUMERIC_BOUNDS)
    if require_target:
        bounds_to_clean[TARGET_COLUMN] = TARGET_BOUND

    for col, bound in bounds_to_clean.items():
        coerced = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        fill_val = float(stats.get(col, bound.default_fallback))
        if not np.isfinite(fill_val):
            fill_val = bound.default_fallback
        coerced = coerced.fillna(fill_val)
        low_clip = bound.low if bound.low_inclusive else max(bound.low + 1e-4, 1e-4)
        out[col] = np.clip(coerced.to_numpy(dtype=np.float64), low_clip, bound.high)

    return out
