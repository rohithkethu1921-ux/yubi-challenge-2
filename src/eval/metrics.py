"""Point accuracy, conformal coverage, and sharpness evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.config import CREDIT_RATING_TIERS, LIQUIDITY_BUCKETS, TARGET_COLUMN
from src.models.calibrator import IntervalPrediction


@dataclass(frozen=True)
class GroupMetrics:
    """Evaluation metrics for a single liquidity or rating stratum."""

    group: str
    count: int
    empirical_coverage: float
    mean_interval_width: float
    mae: float
    rmse: float


@dataclass(frozen=True)
class EvaluationReport:
    """Complete point-accuracy and uncertainty-calibration evaluation report."""

    n_samples: int
    target_coverage: float
    empirical_coverage: float
    coverage_gap: float
    mean_interval_width: float
    median_interval_width: float
    mae: float
    rmse: float
    bias: float
    r2: float
    liquidity_group_metrics: tuple[GroupMetrics, ...]
    rating_group_metrics: tuple[GroupMetrics, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "n_samples": self.n_samples,
            "target_coverage": self.target_coverage,
            "empirical_coverage": self.empirical_coverage,
            "coverage_gap": self.coverage_gap,
            "mean_interval_width": self.mean_interval_width,
            "median_interval_width": self.median_interval_width,
            "mae": self.mae,
            "rmse": self.rmse,
            "bias": self.bias,
            "r2": self.r2,
            "liquidity_group_metrics": [asdict(g) for g in self.liquidity_group_metrics],
            "rating_group_metrics": [asdict(g) for g in self.rating_group_metrics],
        }


def _compute_slice_metrics(
    group_name: str,
    y_true: np.ndarray,
    preds: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> GroupMetrics:
    err = preds - y_true
    abs_err = np.abs(err)
    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower
    return GroupMetrics(
        group=group_name,
        count=int(len(y_true)),
        empirical_coverage=float(np.mean(covered)),
        mean_interval_width=float(np.mean(widths)),
        mae=float(np.mean(abs_err)),
        rmse=float(np.sqrt(np.mean(np.square(err)))),
    )


def evaluate_predictions(
    df: pd.DataFrame,
    prediction: IntervalPrediction,
    target_coverage: float = 0.90,
) -> EvaluationReport:
    """Compute overall and stratified accuracy, coverage, and sharpness metrics."""
    y_true = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    points = prediction.point_estimate
    lower = prediction.lower_bound
    upper = prediction.upper_bound

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty dataset.")
    if not (len(y_true) == len(points) == len(lower) == len(upper)):
        raise ValueError("Prediction lengths must match df length.")

    err = points - y_true
    abs_err = np.abs(err)
    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower

    ss_res = float(np.sum(np.square(err)))
    ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    emp_cov = float(np.mean(covered))
    liq_buckets = prediction.liquidity_bucket.to_numpy()

    liq_groups: list[GroupMetrics] = []
    for bucket in LIQUIDITY_BUCKETS:
        mask = liq_buckets == bucket
        if np.any(mask):
            liq_groups.append(
                _compute_slice_metrics(
                    bucket, y_true[mask], points[mask], lower[mask], upper[mask]
                )
            )

    rating_vals = df["credit_rating_tier"].astype(str).to_numpy()
    rating_groups: list[GroupMetrics] = []
    for tier in CREDIT_RATING_TIERS:
        mask = rating_vals == tier
        if np.any(mask):
            rating_groups.append(
                _compute_slice_metrics(
                    tier, y_true[mask], points[mask], lower[mask], upper[mask]
                )
            )

    return EvaluationReport(
        n_samples=int(len(y_true)),
        target_coverage=float(target_coverage),
        empirical_coverage=emp_cov,
        coverage_gap=emp_cov - float(target_coverage),
        mean_interval_width=float(np.mean(widths)),
        median_interval_width=float(np.median(widths)),
        mae=float(np.mean(abs_err)),
        rmse=float(np.sqrt(np.mean(np.square(err)))),
        bias=float(np.mean(err)),
        r2=float(r2),
        liquidity_group_metrics=tuple(liq_groups),
        rating_group_metrics=tuple(rating_groups),
    )
