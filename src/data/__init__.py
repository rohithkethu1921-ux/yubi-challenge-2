"""Data generation, schema validation, and leakage-safe splitting utilities."""

from src.data.generator import generate_bond_dataset
from src.data.schema import (
    NUMERIC_BOUNDS,
    SchemaValidationError,
    assign_liquidity_bucket,
    compute_fallback_stats,
    sanitize_inputs,
    validate_inputs,
)
from src.data.splits import (
    SplitResult,
    split_dataset,
    verify_no_leakage,
)

__all__ = [
    "NUMERIC_BOUNDS",
    "SchemaValidationError",
    "SplitResult",
    "assign_liquidity_bucket",
    "compute_fallback_stats",
    "generate_bond_dataset",
    "sanitize_inputs",
    "split_dataset",
    "validate_inputs",
    "verify_no_leakage",
]
