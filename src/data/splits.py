"""Leakage-safe temporal and issuer-grouped 3-way dataset splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


SplitMode = Literal["temporal_and_grouped", "temporal", "grouped"]


@dataclass(frozen=True)
class SplitResult:
    """Container holding leakage-free train, calibration, and test partitions."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    mode: SplitMode


def _validate_ratios(train_ratio: float, cal_ratio: float, test_ratio: float) -> None:
    if min(train_ratio, cal_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")
    total = train_ratio + cal_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")


def _partition_ordered(items: np.ndarray, r1: float, r2: float) -> tuple[set, set, set]:
    n = len(items)
    if n < 3:
        raise ValueError(f"Need at least 3 distinct partition keys, got {n}.")
    c1 = max(1, min(n - 2, int(round(n * r1))))
    c2 = max(c1 + 1, min(n - 1, int(round(n * (r1 + r2)))))
    return set(items[:c1]), set(items[c1:c2]), set(items[c2:])


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.50,
    cal_ratio: float = 0.25,
    test_ratio: float = 0.25,
    mode: SplitMode = "temporal_and_grouped",
    seed: int = 42,
) -> SplitResult:
    """Split bond dataset into train, calibration, and test without leakage.

    Modes:
    - "temporal_and_grouped": Guarantees BOTH strict temporal ordering
      (max_date(train) < min_date(cal) <= max_date(cal) < min_date(test))
      AND strictly disjoint issuer_id sets across train, calibration, and test.
    - "temporal": Partitions strictly by unique sorted as_of_date windows.
    - "grouped": Partitions strictly by disjoint issuer_id groups.
    """
    _validate_ratios(train_ratio, cal_ratio, test_ratio)
    if mode not in ("temporal_and_grouped", "temporal", "grouped"):
        raise ValueError(f"Unsupported split mode: {mode}")

    work = df.copy()
    work["as_of_date"] = pd.to_datetime(work["as_of_date"])

    unique_dates = np.sort(work["as_of_date"].unique())
    unique_issuers = np.sort(work["issuer_id"].unique())
    rng = np.random.default_rng(seed)
    shuffled_issuers = rng.permutation(unique_issuers)

    if mode == "temporal":
        d_tr, d_cal, d_te = _partition_ordered(unique_dates, train_ratio, cal_ratio)
        train = work[work["as_of_date"].isin(d_tr)].reset_index(drop=True)
        calibration = work[work["as_of_date"].isin(d_cal)].reset_index(drop=True)
        test = work[work["as_of_date"].isin(d_te)].reset_index(drop=True)
    elif mode == "grouped":
        i_tr, i_cal, i_te = _partition_ordered(shuffled_issuers, train_ratio, cal_ratio)
        train = work[work["issuer_id"].isin(i_tr)].reset_index(drop=True)
        calibration = work[work["issuer_id"].isin(i_cal)].reset_index(drop=True)
        test = work[work["issuer_id"].isin(i_te)].reset_index(drop=True)
    else:
        d_tr, d_cal, d_te = _partition_ordered(unique_dates, train_ratio, cal_ratio)
        i_tr, i_cal, i_te = _partition_ordered(shuffled_issuers, train_ratio, cal_ratio)
        train = work[
            work["as_of_date"].isin(d_tr) & work["issuer_id"].isin(i_tr)
        ].reset_index(drop=True)
        calibration = work[
            work["as_of_date"].isin(d_cal) & work["issuer_id"].isin(i_cal)
        ].reset_index(drop=True)
        test = work[
            work["as_of_date"].isin(d_te) & work["issuer_id"].isin(i_te)
        ].reset_index(drop=True)

    result = SplitResult(train=train, calibration=calibration, test=test, mode=mode)
    verify_no_leakage(result)
    return result


def verify_no_leakage(split: SplitResult) -> None:
    """Assert zero temporal and/or issuer leakage according to the configured split mode."""
    for name, part in (
        ("train", split.train),
        ("calibration", split.calibration),
        ("test", split.test),
    ):
        if len(part) == 0:
            raise AssertionError(f"Split '{name}' is empty under mode '{split.mode}'.")

    if split.mode in ("temporal", "temporal_and_grouped"):
        tr_max = pd.to_datetime(split.train["as_of_date"]).max()
        cal_min = pd.to_datetime(split.calibration["as_of_date"]).min()
        cal_max = pd.to_datetime(split.calibration["as_of_date"]).max()
        te_min = pd.to_datetime(split.test["as_of_date"]).min()
        if not (tr_max < cal_min and cal_max < te_min):
            raise AssertionError(
                f"Temporal leakage detected: train_max={tr_max}, cal=[{cal_min}, {cal_max}], test_min={te_min}."
            )

    if split.mode in ("grouped", "temporal_and_grouped"):
        tr_iss = set(split.train["issuer_id"].unique())
        cal_iss = set(split.calibration["issuer_id"].unique())
        te_iss = set(split.test["issuer_id"].unique())
        if not (tr_iss.isdisjoint(cal_iss) and tr_iss.isdisjoint(te_iss) and cal_iss.isdisjoint(te_iss)):
            raise AssertionError("Issuer leakage detected across train/calibration/test splits.")
