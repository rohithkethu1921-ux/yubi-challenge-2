"""Centralized configuration for illiquid fixed-income valuation and calibration."""

from __future__ import annotations

from dataclasses import dataclass, field


CREDIT_RATING_TIERS: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB")
SECTORS: tuple[str, ...] = (
    "Financials",
    "Industrials",
    "Utilities",
    "Energy",
    "Technology",
    "Healthcare",
)
LIQUIDITY_BUCKETS: tuple[str, ...] = ("illiquid", "semi_liquid", "liquid")
LIQUIDITY_BUCKET_EDGES: tuple[float, float, float, float] = (0.0, 0.33, 0.66, 1.01)

NUMERIC_FEATURES: tuple[str, ...] = (
    "maturity_years",
    "coupon_rate",
    "days_since_last_trade",
    "trade_count_30d",
    "bid_ask_spread_bps",
    "benchmark_yield",
    "realized_vol_bps",
    "liquidity_score",
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "credit_rating_tier",
    "sector",
)
ID_COLUMNS: tuple[str, ...] = (
    "instrument_id",
    "issuer_id",
    "as_of_date",
)
TARGET_COLUMN: str = "clean_price"
FEATURE_COLUMNS: tuple[str, ...] = ID_COLUMNS + NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class DataConfig:
    """Parameters for synthetic fixed-income dataset generation and splitting."""

    n_samples: int = 10000
    n_issuers: int = 160
    n_days: int = 180
    start_date: str = "2025-01-02"
    train_ratio: float = 0.50
    cal_ratio: float = 0.25
    test_ratio: float = 0.25
    split_mode: str = "temporal_and_grouped"
    sample_csv_path: str = "data/sample_bonds.csv"


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for the deterministic point valuation ensemble."""

    hgbr_max_iter: int = 120
    hgbr_max_depth: int = 5
    hgbr_learning_rate: float = 0.08
    hgbr_min_samples_leaf: int = 20
    gbr_n_estimators: int = 80
    gbr_max_depth: int = 4
    gbr_learning_rate: float = 0.08
    ridge_alpha: float = 5.0
    ensemble_weights: tuple[float, float, float] = (0.55, 0.35, 0.10)
    min_price: float = 0.0
    max_price: float = 300.0


@dataclass(frozen=True)
class CalibrationConfig:
    """Parameters for Mondrian conformal prediction and heteroscedastic scaling."""

    target_coverage: float = 0.90
    min_stratum_size: int = 35
    min_scale_floor: float = 0.25
    enforce_liquidity_monotonicity: bool = True


@dataclass(frozen=True)
class BenchmarkConfig:
    """Parameters for latency and throughput benchmarking."""

    n_repeats: int = 15
    warmup_runs: int = 3
    single_row_repeats: int = 40


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration."""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
