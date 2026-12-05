# Yubi Wealth Engineering Campus Challenge — Problem 2
## Illiquid Asset Valuation & Uncertainty Calibration

A deterministic, leakage-safe Python system for valuing illiquid corporate fixed-income instruments (`clean_price`) and calibrating liquidity-aware prediction intervals (`[lower_bound, upper_bound]`) via heteroscedastic Mondrian conformal prediction.

### Architecture Overview

```
yubi-challenge-2/
├── src/
│   ├── config.py             # Pinned hyperparameters, schema constants, bucket definitions
│   ├── data/
│   │   ├── schema.py         # Strict domain/finiteness validation & defensive sanitization
│   │   ├── generator.py      # Deterministic illiquid bond generator (semi-annual PV + noise)
│   │   └── splits.py         # Zero-leakage temporal & issuer-grouped 3-way splits
│   ├── models/
│   │   ├── point_model.py    # Deterministic HGBR + GBR + Ridge ensemble (no ID memorization)
│   │   └── calibrator.py     # NNLS monotonic scale + Mondrian conformal quantiles
│   ├── eval/
│   │   ├── metrics.py        # MAE, RMSE, R2, empirical coverage & group-wise sharpness
│   │   └── benchmark.py      # Batch & single-bond p50/p95/p99 latency + throughput
│   └── pipeline.py           # End-to-end CLI & programmatic runner
└── tests/
    ├── test_invariants.py    # Ordering, finiteness, coverage, monotonicity, leakage, determinism
    └── test_adversarial.py   # Extreme spreads/maturities, stale trades, NaN/Inf, batch stress
```

### Quickstart (Single Command)

**Docker (recommended):**
```bash
docker build -t yubi-p2 . && docker run --rm yubi-p2
```

**Local Python (3.11+):**
```bash
pip install -e ".[dev]" && pytest && python -m src.pipeline
```

Running `python -m src.pipeline` completes in a few seconds, executes full validation, training, Mondrian calibration, out-of-sample evaluation, and inference benchmarking, and saves the deterministic sample dataset to `data/sample_bonds.csv`.
