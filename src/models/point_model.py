"""Deterministic point valuation ensemble for illiquid fixed-income instruments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CREDIT_RATING_TIERS,
    ModelConfig,
    NUMERIC_FEATURES,
    SECTORS,
    TARGET_COLUMN,
)
from src.data.schema import compute_fallback_stats, sanitize_inputs, validate_inputs


class PointValuationEnsemble:
    """Deterministic gradient-boosting + regularized-linear ensemble for bond clean prices.

    Uses fixed random seeds, pure domain feature transformations (no ID memorization or
    hardcoded lookup tables), and supports both strict schema validation and safe
    sanitized inference for adversarial/degraded feeds.
    """

    def __init__(self, config: ModelConfig | None = None, seed: int = 42) -> None:
        self.config = config or ModelConfig()
        self.seed = seed
        self._encoder = OneHotEncoder(
            categories=[list(CREDIT_RATING_TIERS), list(SECTORS)],
            handle_unknown="ignore",
            sparse_output=False,
        )
        self._models: list[object] = []
        self._weights: np.ndarray = np.asarray(self.config.ensemble_weights, dtype=np.float64)
        self._weights = self._weights / np.sum(self._weights)
        self._fallback_stats: dict[str, float] = {}
        self._is_fitted: bool = False

    def _build_estimators(self, seed: int) -> list[object]:
        hgbr = HistGradientBoostingRegressor(
            max_iter=self.config.hgbr_max_iter,
            max_depth=self.config.hgbr_max_depth,
            learning_rate=self.config.hgbr_learning_rate,
            min_samples_leaf=self.config.hgbr_min_samples_leaf,
            l2_regularization=1.0,
            random_state=seed,
        )
        gbr = GradientBoostingRegressor(
            n_estimators=self.config.gbr_n_estimators,
            max_depth=self.config.gbr_max_depth,
            learning_rate=self.config.gbr_learning_rate,
            subsample=0.85,
            random_state=seed + 1,
        )
        ridge = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.config.ridge_alpha, random_state=seed + 2)),
            ]
        )
        return [hgbr, gbr, ridge]

    @staticmethod
    def _engineer_numeric_features(df: pd.DataFrame) -> np.ndarray:
        """Compute deterministic financial and microstructure features."""
        base = df[list(NUMERIC_FEATURES)].to_numpy(dtype=np.float64)
        maturity = df["maturity_years"].to_numpy(dtype=np.float64)
        coupon = df["coupon_rate"].to_numpy(dtype=np.float64)
        days_stale = df["days_since_last_trade"].to_numpy(dtype=np.float64)
        trades = df["trade_count_30d"].to_numpy(dtype=np.float64)
        spread_bps = df["bid_ask_spread_bps"].to_numpy(dtype=np.float64)
        bench_yield = df["benchmark_yield"].to_numpy(dtype=np.float64)
        vol_bps = df["realized_vol_bps"].to_numpy(dtype=np.float64)
        liq_score = df["liquidity_score"].to_numpy(dtype=np.float64)

        safe_yield = np.maximum(0.0, bench_yield)
        discount_proxy = 100.0 / np.power(1.0 + safe_yield / 200.0, 2.0 * np.minimum(maturity, 60.0))
        coupon_yield_diff = coupon - bench_yield
        duration_spread = np.minimum(maturity, 40.0) * coupon_yield_diff

        derived = np.column_stack(
            [
                np.log1p(maturity),
                np.log1p(days_stale),
                np.log1p(trades),
                np.log1p(spread_bps),
                np.log1p(vol_bps),
                coupon_yield_diff,
                duration_spread,
                1.0 - liq_score,
                discount_proxy,
            ]
        )
        return np.hstack([base, derived])

    def _transform_features(self, df: pd.DataFrame, fit_encoder: bool = False) -> np.ndarray:
        num_x = self._engineer_numeric_features(df)
        cat_df = df[list(CATEGORICAL_FEATURES)]
        cat_x = self._encoder.fit_transform(cat_df) if fit_encoder else self._encoder.transform(cat_df)
        return np.hstack([num_x, cat_x])

    def fit(self, train_df: pd.DataFrame) -> PointValuationEnsemble:
        """Validate training inputs and fit the deterministic valuation ensemble."""
        clean_df = validate_inputs(train_df, require_target=True)
        self._fallback_stats = compute_fallback_stats(clean_df)

        x_train = self._transform_features(clean_df, fit_encoder=True)
        y_train = clean_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

        self._models = self._build_estimators(self.seed)
        for model in self._models:
            model.fit(x_train, y_train)

        self._is_fitted = True
        return self

    def predict_oof(self, train_df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
        """Compute issuer-grouped out-of-fold predictions on the training split.

        Used to estimate residual heteroscedasticity strictly within training data
        without touching the held-out calibration split.
        """
        clean_df = validate_inputs(train_df, require_target=True)
        n_groups = clean_df["issuer_id"].nunique()
        actual_splits = min(n_splits, n_groups)
        if actual_splits < 2:
            raise ValueError("Need at least 2 distinct issuers in train_df for grouped OOF.")

        x_all = self._transform_features(clean_df, fit_encoder=True)
        y_all = clean_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
        groups = clean_df["issuer_id"].to_numpy()

        oof_preds = np.zeros(len(clean_df), dtype=np.float64)
        gkf = GroupKFold(n_splits=actual_splits)
        for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(x_all, y_all, groups)):
            fold_models = self._build_estimators(self.seed + 100 + fold_idx * 10)
            fold_pred = np.zeros(len(val_idx), dtype=np.float64)
            for weight, model in zip(self._weights, fold_models):
                model.fit(x_all[tr_idx], y_all[tr_idx])
                fold_pred += weight * model.predict(x_all[val_idx])
            oof_preds[val_idx] = np.clip(fold_pred, self.config.min_price, self.config.max_price)

        return oof_preds

    def predict(self, df: pd.DataFrame, strict: bool = True) -> np.ndarray:
        """Generate finite point estimates for clean_price.

        When strict=True (default), malformed or NaN/Inf inputs raise SchemaValidationError.
        When strict=False, inputs are sanitized cleanly with training medians and clipped bounds.
        """
        if not self._is_fitted:
            raise RuntimeError("PointValuationEnsemble must be fitted before calling predict.")

        clean_df = (
            validate_inputs(df, require_target=False)
            if strict
            else sanitize_inputs(df, fallback_stats=self._fallback_stats, require_target=False)
        )
        x_eval = self._transform_features(clean_df, fit_encoder=False)

        preds = np.zeros(len(clean_df), dtype=np.float64)
        for weight, model in zip(self._weights, self._models):
            preds += weight * model.predict(x_eval)

        preds = np.clip(preds, self.config.min_price, self.config.max_price)
        if not np.all(np.isfinite(preds)):
            raise FloatingPointError("PointValuationEnsemble produced non-finite predictions.")
        return preds
