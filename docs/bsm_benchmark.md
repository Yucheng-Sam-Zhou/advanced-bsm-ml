# BSM Benchmark Baseline
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

This document defines the official BSM baseline used for ML model comparison.

---

## 1. Baseline Definition

### Model
- Chooser option pricing under BSM framework
- Primary predictor: Rubinstein (1991) closed-form chooser value
- Reference implementation: `src/bsm_chooser.py`

### Input Parameters
- Strike: K = 150
- Choice date: T1 = 0.5 years
- Maturity: T2 = 1.0 year
- Dividend yield: `dividend_yield` column (time-varying, rolling 4-quarter estimate)
- Volatility estimator: `vol_12mo` — rolling 252-day realized volatility (primary)
- Risk-free rate: `treasury_10y` — 10-year US Treasury rate
- Random seed: 42

### Validation Proxy
Direct CME chooser transaction prices are unavailable. Baseline metrics are computed as MC (10,000 paths, seed=42) vs Rubinstein analytic price. This measures implementation consistency rather than real-market accuracy. ML models should be evaluated against a realized proxy target when real transaction data becomes available.

---

## 2. Baseline Performance

| Metric | vol_1mo | vol_3mo | vol_12mo |
|---|---|---|---|
| Sample count | 1,749 | 1,729 | 1,639 |
| MAE ($) | 0.2004 | 0.2072 | 0.2108 |
| RMSE ($) | 0.2959 | 0.2890 | 0.2815 |
| R² | 0.9998 | 0.9998 | 0.9997 |

**Note:** These metrics reflect MC vs analytic agreement — not BSM accuracy against real market prices. Residual error is Monte Carlo sampling noise.

---

## 3. Price Distribution Baseline

| Metric | vol_1mo | vol_3mo | vol_12mo |
|---|---|---|---|
| Mean ($) | 45.39 | 45.43 | 46.31 |
| Std ($) | 20.17 | 19.49 | 17.36 |
| Min ($) | 9.56 | 14.92 | 20.35 |
| Max ($) | 112.03 | 96.05 | 94.68 |
| Median ($) | 45.90 | 45.65 | 44.25 |

---

## 4. Regime Diagnostics

### VIX Regime (threshold = 30)

| Regime | Count | Mean Price ($) | Std ($) |
|---|---|---|---|
| High VIX (>30) | 140 | 67.21 | 23.72 |
| Low VIX (≤30) | 1,609 | 43.49 | 18.67 |

### Outlier Flag

| Regime | Count | Mean Price ($) | Std ($) |
|---|---|---|---|
| Outlier days | 58 | 82.80 | 12.04 |
| Normal days | 1,691 | 44.11 | 19.14 |

---

## 5. Benchmark Artifacts

- Validation notebook: `notebooks/validation.ipynb`
- Failure mode plots: `docs/failure_modes.png`
- Benchmark plots: `docs/benchmark.png`
- Error analysis plots: `docs/error_analysis.png`
- Full validation report: `docs/validation_report.md`

---

## 6. ML Comparison Framework

All candidate ML models must be evaluated on the same dataset and compared against this baseline using:

- MAE improvement (%) over BSM baseline
- RMSE improvement (%) over BSM baseline
- Regime-specific error improvements — high VIX and outlier subsets
- R² against realized proxy target

This ensures fair and transparent model comparison beyond aggregate metrics.
