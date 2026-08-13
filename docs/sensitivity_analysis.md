# Week 7 Sensitivity Analysis Report
**Project:** Advanced Chooser Option Pricing Model  
**Date:** August 2026

---

## 1. Overview

This report covers extended sensitivity analysis of the Rubinstein (1991) chooser option pricing model under extreme market scenarios, and SHAP-based feature importance quantification for both pricing approaches. Two parameter baselines are used: the paper's original parameters (August 2021) and the most recent available market data (December 2024).

---

## 2. Extreme Scenario Testing

Scenarios tested:
- **σ × 1.5** — 50% volatility spike
- **r + 200bps** — 200 basis point rate hike
- **Both combined** — simultaneous shocks

### 2.1 Paper Parameters Baseline (August 2021)

S₀ = $156.70, K = $150, r = 0.15%, q = 2.33%, σ = 28.2%, T1 = 0.5yr, T2 = 1.0yr

| Scenario | Chooser Price ($) | vs Baseline |
|---|---|---|
| Baseline | 29.13 | — |
| σ × 1.5 | 43.45 | +49.16% |
| r + 200bps | 29.17 | +0.13% |
| Both combined | 43.24 | +48.43% |

**Key finding:** Volatility dominates entirely. A 50% vol spike increases price by 49%, while a 200bps rate shock changes price by only 0.13%. The combined shock is almost identical to the vol-only shock — confirming that rate sensitivity is negligible for this chooser option configuration.

---

### 2.2 Live Panel Baseline (December 2024)

S₀ = $232.12, K = $150, r = 4.55%, q = 1.98%, σ = 23.3%, T1 = 0.5yr, T2 = 1.0yr

| Scenario | Chooser Price ($) | vs Baseline |
|---|---|---|
| Baseline | 84.63 | — |
| σ × 1.5 | 87.49 | +3.37% |
| r + 200bps | 87.38 | +3.25% |
| Both combined | 89.88 | +6.20% |

**Key finding:** The base price is $84.63 vs $29.13 — nearly 3x higher — because JPM at $232 is deep in-the-money (moneyness 1.55). Under deep ITM conditions, the rate and vol sensitivities become comparable (~3.3% each) and the combined shock is roughly additive (+6.2%). This contrasts sharply with the near-ATM paper parameters where vol dominates and rates are negligible.

**Implication:** Sensitivity is regime-dependent. The paper parameters represent an ATM-like scenario where vol dominates. The current market represents a deep ITM scenario where both vol and rate effects are meaningful — relevant context for the 2024 test set failure discussed in Week 6.

---

## 3. SHAP Feature Analysis

### 3.1 Volatility Prediction — RF (Approach 1)

![SHAP VIX Sentiment](../figures/shap_vix_sentiment.png)

| Feature | Mean \|SHAP\| |
|---|---|
| `vix_close` | 0.0958 |
| `sentiment_proxy` | 0.0060 |

VIX is 16x more important than sentiment proxy for volatility prediction. The scatter plot shows a nonlinear VIX effect — negative SHAP during calm periods (VIX 12–20) indicating mean reversion, with sharp positive spikes during stress events (VIX > 28). Sentiment proxy is near-zero throughout, confirming it adds no independent information beyond VIX.

---

### 3.2 Pricing — GBDT (Approach 2)

![SHAP Pricing Bar](../figures/shap/shap_pricing_gbdt_bar.png)

![SHAP Pricing Summary](../figures/shap/shap_pricing_gbdt_summary.png)

| Feature | Mean \|SHAP\| |
|---|---|
| `treasury_10y` | 6.667 |
| `treasury_3m` | 6.661 |
| `vix_close` | 5.034 |
| `jpm_high` | 3.640 |
| `moneyness` | 2.974 |
| `vol_12mo` | 2.954 |
| `sentiment_proxy` | 0.196 |
| `trading_day` | 0.000 |

Treasury rates dominate pricing SHAP — both `treasury_10y` and `treasury_3m` have the highest importance. This is consistent with the target being `chooser_realized_payoff_pv` — a discounted real payoff where the discount rate directly affects the present value. `vix_close` is third, `moneyness` fifth — confirming price level relative to strike matters for real payoff outcomes.

`sentiment_proxy` is 26x less important than `vix_close` for pricing — confirming the proxy adds negligible information. `trading_day` has exactly zero importance — the model correctly ignores the weekend/holiday flag.

**Comparison with vol prediction SHAP (Approach 1):**
Vol prediction is dominated by `vol_12mo` and `vix_close` — volatility-level features. Pricing is dominated by Treasury rates and price levels — discount and intrinsic value features. The two approaches learn fundamentally different patterns from the same feature set, consistent with their different targets.

---

## 4. Limitations

**Sentiment proxy remains VIX-derived**
`sentiment_proxy` is `1 - normalized_VIX` — a mathematical transformation of VIX. Its near-zero SHAP confirms it adds no independent signal. Real news-based sentiment (Alpha Vantage, partially collected) would provide a genuinely independent feature.

**GBDT trained for interpretability only**
The GBDT in Section 3.2 was trained on train+val with fixed hyperparameters (n_estimators=300, max_depth=3, lr=0.05) specifically for SHAP computation. Hyperparameters were not optimized via cross-validation. SHAP values reflect relative feature importance, not absolute dollar contributions.

**Deterministic scenario shifts**
Extreme scenarios apply fixed shocks to σ and r only. Dividend yield, correlation structure, and moneyness are held constant — real market stress events typically affect all parameters simultaneously.
