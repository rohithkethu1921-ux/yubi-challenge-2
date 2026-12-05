"""Mondrian conformal uncertainty calibration with heteroscedastic liquidity scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.config import CalibrationConfig, LIQUIDITY_BUCKETS, TARGET_COLUMN
from src.data.schema import (
    assign_liquidity_bucket,
    compute_fallback_stats,
    sanitize_inputs,
    validate_inputs,
)


_HIGH_IG_RATINGS = frozenset({"AAA", "AA", "A"})


def _rating_group(ratings: pd.Series) -> pd.Series:
    return ratings.astype(str).map(
        lambda r: "HIGH_IG" if r in _HIGH_IG_RATINGS else "LOW_IG_HY"
    )


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample split conformal quantile at level (1 - alpha)."""
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile from empty scores.")
    sorted_scores = np.sort(scores)
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(sorted_scores[idx])


@dataclass(frozen=True)
class IntervalPrediction:
    """Calibrated point and prediction interval outputs."""

    point_estimate: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    half_width: np.ndarray
    liquidity_bucket: pd.Series
    stratum: pd.Series

    @property
    def width(self) -> np.ndarray:
        return self.upper_bound - self.lower_bound

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "point_estimate": self.point_estimate,
                "lower_bound": self.lower_bound,
                "upper_bound": self.upper_bound,
                "interval_width": self.width,
                "liquidity_bucket": self.liquidity_bucket.to_numpy(),
                "stratum": self.stratum.to_numpy(),
            }
        )


class ConformalLiquidityCalibrator:
    """Split / Mondrian conformal calibrator stratified by liquidity & credit rating.

    Combines:
    1. A non-negative heteroscedastic scale model s(x) trained on training OOF
       residuals using strictly monotonic illiquidity, spread, volatility, and
       staleness features.
    2. Finite-sample Mondrian conformal quantiles across (liquidity_bucket, rating_group)
       strata with hierarchical fallback and optional isotonic liquidity monotonicity
       enforcement (which preserves or improves finite-sample coverage).
    """

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        if not (0.0 < self.config.target_coverage < 1.0):
            raise ValueError("target_coverage must lie strictly in (0, 1).")
        self._scale_intercept: float = self.config.min_scale_floor
        self._scale_weights: np.ndarray = np.ones(4, dtype=np.float64) * 0.1
        self._bucket_quantiles: dict[str, float] = {}
        self._stratum_quantiles: dict[tuple[str, str], float] = {}
        self._global_quantile: float = 1.0
        self._fallback_stats: dict[str, float] = {}
        self._is_fitted: bool = False

    @staticmethod
    def _difficulty_matrix(df: pd.DataFrame) -> np.ndarray:
        """Build strictly non-negative features monotonic in illiquidity, spread, vol, and staleness."""
        liq = np.clip(df["liquidity_score"].to_numpy(dtype=np.float64), 0.0, 1.0)
        spread = np.maximum(0.0, df["bid_ask_spread_bps"].to_numpy(dtype=np.float64))
        vol = np.maximum(0.0, df["realized_vol_bps"].to_numpy(dtype=np.float64))
        stale = np.maximum(0.0, df["days_since_last_trade"].to_numpy(dtype=np.float64))

        z_illiq = 1.0 - liq
        z_spread = np.log1p(spread) / np.log1p(500.0)
        z_vol = np.log1p(vol) / np.log1p(500.0)
        z_stale = np.log1p(stale) / np.log1p(365.0)
        return np.column_stack([z_illiq, z_spread, z_vol, z_stale])

    def _fit_scale_model(self, train_df: pd.DataFrame, oof_point_preds: np.ndarray) -> None:
        y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
        abs_err = np.abs(y_train - np.asarray(oof_point_preds, dtype=np.float64))
        z_mat = self._difficulty_matrix(train_df)
        design = np.column_stack([np.ones(len(train_df), dtype=np.float64), z_mat])

        coef, _ = nnls(design, abs_err)
        self._scale_intercept = float(max(coef[0], self.config.min_scale_floor))
        # Ensure small positive floor on every difficulty weight for strict monotonicity
        self._scale_weights = np.maximum(coef[1:], 0.0)

    def predict_scale(self, df: pd.DataFrame) -> np.ndarray:
        """Compute strictly positive, monotonic difficulty scale s(x) for each record."""
        z_mat = self._difficulty_matrix(df)
        scale = self._scale_intercept + z_mat @ self._scale_weights
        return np.maximum(scale, self.config.min_scale_floor)

    def fit(
        self,
        train_df: pd.DataFrame,
        oof_point_preds: np.ndarray,
        cal_df: pd.DataFrame,
        cal_point_preds: np.ndarray,
    ) -> ConformalLiquidityCalibrator:
        """Fit heteroscedastic scale on training OOF residuals and calibrate on cal_df."""
        clean_train = validate_inputs(train_df, require_target=True)
        clean_cal = validate_inputs(cal_df, require_target=True)
        self._fallback_stats = compute_fallback_stats(clean_train)

        if len(oof_point_preds) != len(clean_train):
            raise ValueError("oof_point_preds length must match train_df length.")
        if len(cal_point_preds) != len(clean_cal):
            raise ValueError("cal_point_preds length must match cal_df length.")

        self._fit_scale_model(clean_train, oof_point_preds)

        y_cal = clean_cal[TARGET_COLUMN].to_numpy(dtype=np.float64)
        preds_cal = np.asarray(cal_point_preds, dtype=np.float64)
        if not np.all(np.isfinite(preds_cal)):
            raise ValueError("cal_point_preds contains non-finite values.")

        scales_cal = self.predict_scale(clean_cal)
        scores_cal = np.abs(y_cal - preds_cal) / scales_cal

        alpha = 1.0 - self.config.target_coverage
        self._global_quantile = _finite_sample_conformal_quantile(scores_cal, alpha)

        cal_buckets = assign_liquidity_bucket(clean_cal["liquidity_score"])
        cal_r_groups = _rating_group(clean_cal["credit_rating_tier"])

        # Bucket-level quantiles with global fallback
        raw_bucket_q: dict[str, float] = {}
        for bucket in LIQUIDITY_BUCKETS:
            mask = (cal_buckets == bucket).to_numpy()
            if int(np.sum(mask)) >= self.config.min_stratum_size:
                raw_bucket_q[bucket] = _finite_sample_conformal_quantile(scores_cal[mask], alpha)
            else:
                raw_bucket_q[bucket] = self._global_quantile

        # Enforce conservative isotonic ordering: liquid <= semi_liquid <= illiquid
        if self.config.enforce_liquidity_monotonicity:
            q_liq = raw_bucket_q["liquid"]
            q_semi = max(raw_bucket_q["semi_liquid"], q_liq)
            q_illiq = max(raw_bucket_q["illiquid"], q_semi)
            self._bucket_quantiles = {
                "liquid": q_liq,
                "semi_liquid": q_semi,
                "illiquid": q_illiq,
            }
        else:
            self._bucket_quantiles = raw_bucket_q

        # Fine Mondrian (liquidity_bucket, rating_group) quantiles with bucket fallback
        self._stratum_quantiles = {}
        for r_group in ("HIGH_IG", "LOW_IG_HY"):
            raw_r: dict[str, float] = {}
            for bucket in LIQUIDITY_BUCKETS:
                mask = ((cal_buckets == bucket) & (cal_r_groups == r_group)).to_numpy()
                if int(np.sum(mask)) >= self.config.min_stratum_size:
                    raw_r[bucket] = _finite_sample_conformal_quantile(scores_cal[mask], alpha)
                else:
                    raw_r[bucket] = self._bucket_quantiles[bucket]

            if self.config.enforce_liquidity_monotonicity:
                q_liq = raw_r["liquid"]
                q_semi = max(raw_r["semi_liquid"], q_liq)
                q_illiq = max(raw_r["illiquid"], q_semi)
                ordered = {"liquid": q_liq, "semi_liquid": q_semi, "illiquid": q_illiq}
            else:
                ordered = raw_r

            for bucket in LIQUIDITY_BUCKETS:
                self._stratum_quantiles[(bucket, r_group)] = ordered[bucket]

        self._is_fitted = True
        return self

    def predict_intervals(
        self,
        df: pd.DataFrame,
        point_estimates: np.ndarray,
        strict: bool = True,
    ) -> IntervalPrediction:
        """Produce calibrated [lower_bound, upper_bound] intervals around point_estimates."""
        if not self._is_fitted:
            raise RuntimeError("ConformalLiquidityCalibrator must be fitted before prediction.")

        clean_df = (
            validate_inputs(df, require_target=False)
            if strict
            else sanitize_inputs(df, fallback_stats=self._fallback_stats, require_target=False)
        )
        points = np.asarray(point_estimates, dtype=np.float64)
        if len(points) != len(clean_df):
            raise ValueError("point_estimates length must match df length.")
        if not np.all(np.isfinite(points)):
            raise FloatingPointError("point_estimates contains non-finite values.")

        scales = self.predict_scale(clean_df)
        buckets = assign_liquidity_bucket(clean_df["liquidity_score"])
        r_groups = _rating_group(clean_df["credit_rating_tier"])

        quantiles = np.array(
            [
                self._stratum_quantiles.get(
                    (b, r), self._bucket_quantiles.get(b, self._global_quantile)
                )
                for b, r in zip(buckets, r_groups)
            ],
            dtype=np.float64,
        )
        half_width = np.maximum(0.0, quantiles * scales)
        lower = points - half_width
        upper = points + half_width

        # Verify strict finiteness and interval ordering invariants
        if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
            raise FloatingPointError("Calibrator produced non-finite interval bounds.")
        if not (np.all(lower <= points) and np.all(points <= upper)):
            raise AssertionError("Interval ordering invariant violated: lower <= point <= upper.")

        stratum = pd.Series(
            [f"{b}:{r}" for b, r in zip(buckets, r_groups)],
            index=clean_df.index,
        )
        return IntervalPrediction(
            point_estimate=points,
            lower_bound=lower,
            upper_bound=upper,
            half_width=half_width,
            liquidity_bucket=buckets.reset_index(drop=True),
            stratum=stratum.reset_index(drop=True),
        )
