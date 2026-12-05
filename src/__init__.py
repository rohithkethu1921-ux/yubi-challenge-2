"""Yubi Challenge 2: Illiquid Asset Valuation & Uncertainty Calibration."""

import os

# Avoid deprecated `wmic` subprocess probing in joblib on Windows hosts.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 2))

