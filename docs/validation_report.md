# BSM Chooser Option Pricing — Validation Report
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

---

## Executive Summary

This report evaluates the BSM chooser option pricing model and formalizes a performance baseline for subsequent ML benchmarking. Direct CME chooser transaction prices are not publicly available — validation is conducted using Monte Carlo simulation (10,000 paths, seed=42) as a proxy against the Rubinstein analytic formula. Results confirm correct model implementation with near-perfect agreement between methods, while failure mode analysis reveals systematic pricing limitations under volatile and sentiment-driven market regimes.

---

## 1. Validation Objective

1. Quantify baseline pricing accuracy using MAE, RMSE, and R².
2. Diagnose failure patterns across volatility and sentiment regimes.
3. Produce benchmark artifacts for ML model comparison.

---

## 2. Methodology

### Data Inputs
- JPM daily prices: `data/processed/features.csv`
- Model parameters: `config/model_params.yaml`

### Proxy Construction
Direct CME chooser transaction prices are not available. Monte Carlo simulation (10,000 paths, seed=42) is used as the proxy actual, compared against the Rubinstein analytic closed-form price. This validates implementation correctness rather than real-market accuracy.

For each valuation date `t`:
1. Compute analytic chooser price using Rubinstein (1991) closed-form.
2. Simulate 10,000 GBM paths to compute MC chooser price.
3. Compute error metrics between analytic and MC prices.

### Parameters
- Strike: K = $150
- Choice date: T1 = 0.5 years
- Maturity: T2 = 1.0 year
- Volatility inputs tested: `vol_1mo` (21-day), `vol_3mo` (63-day), `vol_12mo` (252-day)
- Regime threshold: VIX > 30 classified as high volatility
- Random seed: 42

---

## 3. Results

### 3.1 Overall Metrics by Volatility Input

| Vol Input | Rows | MAE ($) | RMSE ($) | R² |
|---|---|---|---|---|
| vol_1mo | 1,749 | 0.2004 | 0.2959 | 0.9998 |
| vol_3mo | 1,729 | 0.2072 | 0.2890 | 0.9998 |
| vol_12mo | 1,639 | 0.2108 | 0.2815 | 0.9997 |

R² near 1.0 across all inputs confirms MC and analytic implementations are consistent. Residual error reflects Monte Carlo sampling noise (~$0.20 MAE).

### 3.2 Regime Analysis

| Regime | Mean Chooser Price ($) | Std ($) |
|---|---|---|
| High VIX (>30) | 67.21 | 23.72 |
| Low VIX (≤30) | 43.49 | 18.67 |
| Outlier days | 82.80 | 12.04 |
| Normal days | 44.11 | 19.14 |

BSM prices chooser options 54% higher during high volatility periods and 88% higher on outlier days — confirming extreme sensitivity to market regime.

### 3.3 Volatility Input Sensitivity

| Metric | vol_1mo | vol_3mo | vol_12mo |
|---|---|---|---|
| Mean ($) | 45.39 | 45.43 | 46.31 |
| Std ($) | 20.17 | 19.49 | 17.36 |
| Min ($) | 9.56 | 14.92 | 20.35 |
| Max ($) | 112.03 | 96.05 | 94.68 |
| Price spread range ($) | — | — | -28.21 to +39.38 |

`vol_12mo` is the most stable input, consistent with its 1-year horizon matching T2. `vol_1mo` captures regime changes more aggressively — useful for failure mode analysis but noisier for pricing.

---

## 4. Diagnostic Visuals

Plots saved to `docs/`:

- `failure_modes.png` — volatility sensitivity, chooser vs VIX, sentiment impact gap
- `benchmark.png` — chooser price distribution by VIX regime and outlier flag
- `error_analysis.png` — pricing error over time, 60-day rolling MAE

---

## 5. Limitations

**Monte Carlo noise**
MC introduces stochastic noise (~$0.20 MAE per prediction), which obscures the genuine pricing error signal in temporal analysis. A deterministic proxy would produce cleaner error diagnostics.

**No real market prices**
Error metrics measure MC vs analytic agreement — not BSM accuracy against real transaction prices. This distinction must be acknowledged in cross-model comparisons.

**Constant volatility**
BSM assumes σ is fixed over the option's life. The volatility sensitivity analysis shows up to $39 price disagreement between short and long-term vol inputs — confirming this assumption is materially violated in practice.

**Sentiment gap**
BSM is entirely blind to sentiment. The failure mode analysis shows no relationship between sentiment proxy movements and BSM pricing adjustments — a systematic gap that ML models are intended to address.

---

## 6. Benchmark Conclusion

The BSM model is correctly implemented and produces stable, consistent prices across market regimes. The benchmark establishes:

- MAE ≈ $0.20–0.21, RMSE ≈ $0.28–0.30, R² ≈ 0.9997–0.9998 (MC vs analytic, seed=42)
- Mean chooser price ≈ $45–46 across 2018–2024
- Pricing increases 54% during high VIX periods and 88% on outlier days

These results confirm BSM as a valid reference model while highlighting clear headroom for ML improvement — particularly under volatile regimes and sentiment-driven market conditions.
