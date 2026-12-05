# Technical Submission Report — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

## 1. Candidate & Submission Metadata
- **Candidate Name:** `Kethu Sai Rohith Reddy`
- **Institution & Roll Identifier:** `VIT-AP University | 23BCE20221`
- **Email:** `rohithkethu1921@gmail.com`
- **GitHub Repository Link:** https://github.com/rohithkethu1921-ux/yubi-challenge-2
- **Target Commit Hash:** `d69e4d74fd659b80c202c0e932ee4b822af00341`
- **Submission Date:** `2026-12-06`

## 2. Problem Statement & Domain Framing
Illiquid corporate bonds trade infrequently, causing stale marks, wide bid-ask spreads, and heteroscedastic pricing uncertainty. A single point estimate without calibrated uncertainty obscures valuation risk across liquidity regimes. This system models `clean_price` (par = 100.0) alongside calibrated 90% prediction intervals `[lower_bound, upper_bound]` that adapt dynamically to microstructure illiquidity, spread width, realized volatility, and credit rating tier.

## 3. System Architecture & Leakage-Safe Data Pipeline
- **Strict Validation (`src/data/schema.py`):** Enforces column completeness, non-null identifiers, valid dates, categorical domains (`AAA`–`BB`, 6 sectors), finiteness (no `NaN`/`Inf`), and physical bounds (`maturity_years` in `(0, 100]`, `liquidity_score` in `[0, 1]`). A secondary `sanitize_inputs` path handles degraded feeds safely without `NaN`/`Inf` leakage.
- **Deterministic Generator (`src/data/generator.py`):** Simulates 10,000 bond observations across 160 issuers and 180 business days using semi-annual discounted cash flows, credit/illiquidity spreads, and heteroscedastic pricing noise.
- **Zero-Leakage Splits (`src/data/splits.py`):** Default `temporal_and_grouped` mode enforces strictly disjoint future date windows (`max(train) < min(cal) <= max(cal) < min(test)`) and strictly disjoint `issuer_id` sets across train, calibration, and test splits, verified programmatically by `verify_no_leakage`.

## 4. Valuation & Uncertainty Calibration Methodology
- **Point Estimator (`src/models/point_model.py`):** A fixed-seed ensemble blending `HistGradientBoostingRegressor` (0.55), `GradientBoostingRegressor` (0.35), and standardized `Ridge` regression (0.10) over domain features (log-maturity, log-spread, coupon-yield differential, duration proxy, discount proxy, and one-hot rating/sector encodings). Issuer/instrument IDs are excluded so unseen issuers generalize cleanly.
- **Calibrator (`src/models/calibrator.py`):** Uses 3-fold issuer-grouped out-of-fold training residuals to fit a non-negative least-squares (`nnls`) difficulty scale $s(x)$ over $(1 - \text{liquidity\_score})$, $\log(1+\text{spread})$, $\log(1+\text{vol})$, and $\log(1+\text{staleness})$ with positive slope floors. Held-out calibration residuals $|y - \hat{y}| / s(x)$ yield finite-sample Mondrian quantiles across `(liquidity_bucket, rating_group)` strata, with conservative cumulative-max isotonic ordering (`liquid <= semi_liquid <= illiquid`) preserving finite-sample coverage and guaranteeing liquidity monotonicity.

## 5. Invariant Guarantees & Adversarial Robustness
`tests/test_invariants.py` verifies `lower <= point <= upper`, finiteness, target empirical coverage, strict width monotonicity across liquidity/spread/volatility sweeps, zero temporal/issuer leakage, and bitwise determinism. `tests/test_adversarial.py` verifies extreme spreads (4,900 bps), near-zero/99-year maturities, stale trades (2,500 days), unseen issuers, `NaN`/`Inf` rejection/sanitization, and 10,000-row batch stress throughput.

## 6. Measured Evaluation & Benchmark Results
Observed from `pytest` and `python -m src.pipeline` (`seed=42`, `temporal_and_grouped` split: 2,486 train / 644 calibration / 657 test):
- **Test Suite:** `11 passed in 26.69s` (6 adversarial + 5 invariant tests)
- **Held-Out Accuracy (Test n = 657):** MAE = `2.2154`, RMSE = `2.9428`, $R^2$ = `0.8885`
- **Calibration (Target 90.00%):** Empirical Coverage = `95.13%` (`+5.13%` gap), Mean Width = `11.1952` (median `11.0991`)
- **Liquidity Group Coverage / Mean Width / MAE:**
  - `illiquid` (n=174): `93.10%` / `14.7574` / `2.9386`
  - `semi_liquid` (n=271): `95.57%` / `11.2254` / `2.2658`
  - `liquid` (n=212): `96.23%` / `8.2329` / `1.5575`
- **Latency & Throughput:** Batch (n=657) p50/p95/p99 = `44.23` / `46.82` / `47.09` ms (`15,602` rows/s); Single-bond p50/p95/p99 = `20.80` / `25.73` / `27.92` ms; Total pipeline runtime = `8.19` s.

## 7. Reproducibility & Execution
Single-command Docker verification:
```bash
docker build -t yubi-p2 . && docker run --rm yubi-p2
```
Local execution runs end-to-end in under 10 seconds and writes `data/sample_bonds.csv`.

## 8. AI Assistance Audit Log
- **Tooling Used:** Antigravity AI coding assistant (Gemini) for scaffolding, test generation, and iterative profiling.
- **Human/Run Inspection & Fix Entry:** Initial execution (`n_samples=8000`, `min_stratum_size=15`, `5-fold` OOF) revealed two defects: (1) `illiquid` test support was starved at `n=4` and `liquid` under-covered at `79.49%` due to issuer-clustered small strata in `src/data/generator.py` and `src/config.py`, and (2) `GBR`/`HGBR` OOF fitting took `38.21 s` with Windows `wmic` subprocess warnings in `joblib`. We recalibrated `latent_illiq` and decay constants in `src/data/generator.py`, increased `n_samples=10000`, `n_issuers=160`, and `min_stratum_size=35` in `src/config.py`, reduced OOF folds to `3` in `src/pipeline.py`, and set `LOKY_MAX_CPU_COUNT` in `src/__init__.py`. Re-running verified `174` `illiquid` test samples, `>=93.10%` coverage across all liquidity buckets, and `8.19 s` end-to-end runtime.
