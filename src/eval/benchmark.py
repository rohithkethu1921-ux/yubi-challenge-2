"""Latency and throughput benchmarking for batch and single-bond inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BenchmarkReport:
    """Latency percentiles (ms) and throughput (rows/sec) for inference."""

    batch_size: int
    n_repeats: int
    batch_p50_ms: float
    batch_p95_ms: float
    batch_p99_ms: float
    batch_mean_ms: float
    throughput_rows_per_sec: float
    single_row_p50_ms: float
    single_row_p95_ms: float
    single_row_p99_ms: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def benchmark_inference(
    predict_fn: Callable[[pd.DataFrame], object],
    df: pd.DataFrame,
    n_repeats: int = 15,
    warmup_runs: int = 3,
    single_row_repeats: int = 40,
) -> BenchmarkReport:
    """Measure batch and single-row p50/p95/p99 latency and batch throughput."""
    if len(df) == 0:
        raise ValueError("Benchmark input DataFrame must not be empty.")

    # Warmup runs
    for _ in range(warmup_runs):
        predict_fn(df)

    batch_times_ms: list[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        predict_fn(df)
        t1 = time.perf_counter()
        batch_times_ms.append((t1 - t0) * 1000.0)

    batch_arr = np.asarray(batch_times_ms, dtype=np.float64)
    mean_ms = float(np.mean(batch_arr))
    throughput = float(len(df) / (mean_ms / 1000.0)) if mean_ms > 0.0 else 0.0

    # Single-row real-time valuation latency
    single_row = df.iloc[[0]].copy()
    predict_fn(single_row)
    single_times_ms: list[float] = []
    for _ in range(single_row_repeats):
        t0 = time.perf_counter()
        predict_fn(single_row)
        t1 = time.perf_counter()
        single_times_ms.append((t1 - t0) * 1000.0)

    single_arr = np.asarray(single_times_ms, dtype=np.float64)

    return BenchmarkReport(
        batch_size=int(len(df)),
        n_repeats=int(n_repeats),
        batch_p50_ms=float(np.percentile(batch_arr, 50)),
        batch_p95_ms=float(np.percentile(batch_arr, 95)),
        batch_p99_ms=float(np.percentile(batch_arr, 99)),
        batch_mean_ms=mean_ms,
        throughput_rows_per_sec=throughput,
        single_row_p50_ms=float(np.percentile(single_arr, 50)),
        single_row_p95_ms=float(np.percentile(single_arr, 95)),
        single_row_p99_ms=float(np.percentile(single_arr, 99)),
    )
