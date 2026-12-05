"""End-to-end training, conformal calibration, evaluation, and benchmarking pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import pandas as pd

from src.config import PipelineConfig
from src.data.generator import generate_bond_dataset
from src.data.schema import validate_inputs
from src.data.splits import SplitResult, split_dataset
from src.eval.benchmark import BenchmarkReport, benchmark_inference
from src.eval.metrics import EvaluationReport, evaluate_predictions
from src.models.calibrator import ConformalLiquidityCalibrator, IntervalPrediction
from src.models.point_model import PointValuationEnsemble


class IlliquidValuationSystem:
    """Unified point estimator + Mondrian conformal uncertainty calibrator."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.point_model = PointValuationEnsemble(
            config=self.config.model, seed=self.config.seed
        )
        self.calibrator = ConformalLiquidityCalibrator(config=self.config.calibration)

    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame) -> IlliquidValuationSystem:
        """Fit point model on train_df, OOF difficulty scale on train_df, and conformal quantiles on cal_df."""
        oof_preds = self.point_model.predict_oof(train_df, n_splits=3)
        self.point_model.fit(train_df)
        cal_preds = self.point_model.predict(cal_df, strict=True)
        self.calibrator.fit(train_df, oof_preds, cal_df, cal_preds)
        return self

    def predict(self, df: pd.DataFrame, strict: bool = True) -> IntervalPrediction:
        """Predict clean_price point estimate and calibrated [lower_bound, upper_bound]."""
        point_preds = self.point_model.predict(df, strict=strict)
        return self.calibrator.predict_intervals(df, point_preds, strict=strict)


@dataclass(frozen=True)
class PipelineResult:
    """Artifacts and reports produced by an end-to-end pipeline execution."""

    dataset: pd.DataFrame
    splits: SplitResult
    system: IlliquidValuationSystem
    test_predictions: IntervalPrediction
    evaluation: EvaluationReport
    benchmark: BenchmarkReport
    elapsed_seconds: float
    sample_csv_path: Path | None


def run_pipeline(
    config: PipelineConfig | None = None,
    save_sample_csv: bool = True,
) -> PipelineResult:
    """Execute the full deterministic illiquid valuation and calibration pipeline."""
    cfg = config or PipelineConfig()
    t_start = time.perf_counter()

    # 1. Deterministic synthetic dataset generation & strict schema validation
    raw_df = generate_bond_dataset(
        n_samples=cfg.data.n_samples,
        n_issuers=cfg.data.n_issuers,
        n_days=cfg.data.n_days,
        start_date=cfg.data.start_date,
        seed=cfg.seed,
    )
    dataset = validate_inputs(raw_df, require_target=True)

    saved_path: Path | None = None
    if save_sample_csv:
        saved_path = Path(cfg.data.sample_csv_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(saved_path, index=False)

    # 2. Leakage-safe temporal & issuer-grouped splitting
    splits = split_dataset(
        dataset,
        train_ratio=cfg.data.train_ratio,
        cal_ratio=cfg.data.cal_ratio,
        test_ratio=cfg.data.test_ratio,
        mode=cfg.data.split_mode,  # type: ignore[arg-type]
        seed=cfg.seed,
    )

    # 3. Fit ensemble and Mondrian conformal calibrator
    system = IlliquidValuationSystem(config=cfg)
    system.fit(splits.train, splits.calibration)

    # 4. Evaluate out-of-sample on future unseen issuers
    test_preds = system.predict(splits.test, strict=True)
    eval_report = evaluate_predictions(
        splits.test,
        test_preds,
        target_coverage=cfg.calibration.target_coverage,
    )

    # 5. Benchmark batch and single-bond inference latency/throughput
    bench_report = benchmark_inference(
        predict_fn=lambda batch: system.predict(batch, strict=True),
        df=splits.test,
        n_repeats=cfg.benchmark.n_repeats,
        warmup_runs=cfg.benchmark.warmup_runs,
        single_row_repeats=cfg.benchmark.single_row_repeats,
    )

    elapsed = time.perf_counter() - t_start
    return PipelineResult(
        dataset=dataset,
        splits=splits,
        system=system,
        test_predictions=test_preds,
        evaluation=eval_report,
        benchmark=bench_report,
        elapsed_seconds=elapsed,
        sample_csv_path=saved_path,
    )


def format_report(result: PipelineResult) -> str:
    """Format a human-readable summary report for CLI output."""
    ev = result.evaluation
    bm = result.benchmark
    lines = [
        "=" * 72,
        "Yubi Challenge 2 — Illiquid Asset Valuation & Uncertainty Calibration",
        "=" * 72,
        f"Dataset rows: {len(result.dataset)} | "
        f"Splits (train/cal/test): {len(result.splits.train)} / "
        f"{len(result.splits.calibration)} / {len(result.splits.test)} "
        f"[{result.splits.mode}]",
    ]
    if result.sample_csv_path is not None:
        lines.append(f"Sample CSV saved: {result.sample_csv_path}")
    lines.extend(
        [
            "",
            "Point & Uncertainty Metrics (Held-out Future Unseen Issuers):",
            f"  MAE:                   {ev.mae:.4f}",
            f"  RMSE:                  {ev.rmse:.4f}",
            f"  R2:                    {ev.r2:.4f}",
            f"  Target Coverage:       {ev.target_coverage:.2%}",
            f"  Empirical Coverage:    {ev.empirical_coverage:.2%} (gap: {ev.coverage_gap:+.2%})",
            f"  Mean Interval Width:   {ev.mean_interval_width:.4f}",
            f"  Median Interval Width: {ev.median_interval_width:.4f}",
            "",
            "Group-wise Metrics by Liquidity Bucket:",
            f"  {'Bucket':<14} {'Count':>6} {'Coverage':>10} {'MeanWidth':>11} {'MAE':>8} {'RMSE':>8}",
        ]
    )
    for g in ev.liquidity_group_metrics:
        lines.append(
            f"  {g.group:<14} {g.count:>6d} {g.empirical_coverage:>9.2%} "
            f"{g.mean_interval_width:>11.4f} {g.mae:>8.4f} {g.rmse:>8.4f}"
        )
    lines.extend(
        [
            "",
            "Inference Benchmark:",
            f"  Batch (n={bm.batch_size}): "
            f"p50={bm.batch_p50_ms:.2f} ms | p95={bm.batch_p95_ms:.2f} ms | "
            f"p99={bm.batch_p99_ms:.2f} ms | throughput={bm.throughput_rows_per_sec:,.0f} rows/s",
            f"  Single-bond:     "
            f"p50={bm.single_row_p50_ms:.2f} ms | p95={bm.single_row_p95_ms:.2f} ms | "
            f"p99={bm.single_row_p99_ms:.2f} ms",
            f"  Total pipeline runtime: {result.elapsed_seconds:.2f} s",
            "=" * 72,
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Yubi Challenge 2 illiquid valuation & conformal calibration pipeline."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--sample-csv",
        type=str,
        default="data/sample_bonds.csv",
        help="Path to write deterministic sample dataset CSV.",
    )
    args = parser.parse_args()

    default_cfg = PipelineConfig()
    cfg = PipelineConfig(
        seed=args.seed,
        data=type(default_cfg.data)(sample_csv_path=args.sample_csv),
    )
    result = run_pipeline(config=cfg, save_sample_csv=True)
    print(format_report(result))


if __name__ == "__main__":
    main()
