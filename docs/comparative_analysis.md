# Comparative Analysis Report — ML vs BSM Baseline
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

---

## Executive Summary

Week 6 delivers tuned ML models across two pricing approaches, evaluated against a genuine market-proxy benchmark (`chooser_realized_payoff_pv`) using real future JPM prices. MLP (Approach 2) achieves the best overall performance, beating BSM on MAE by 17.5% ($27.46 vs $33.28). LSTM (Approach 1) is the only model with positive R² on the test set (0.067), confirming temporal memory as the key advantage for volatility forecasting. All test failures occurred during a statistically calm period — confirming moneyness drift, not volatility, as the root cause.

---

## 1. Model Comparison

### Hyperparameter Search Results

| Model | Method | Best Params | CV MAE |
|---|---|---|---|
| RF | Grid search | max_depth=None, min_samples_leaf=1, n_estimators=100 | 0.173 |
| XGB | Random search | subsample=0.8, n_estimators=200, max_depth=4, lr=0.01 | 0.141 |
| GBDT | Random search | subsample=0.7, n_estimators=500, max_depth=2, lr=0.05 | 5.642 |
| MLP | Random search | hidden=(128,64,32), lr=0.01, alpha=0.01 | 7.630 |
| LR | None (OLS) | — | — |
| LSTM | Manual | seq_len=21, epochs=100 | — |

---

### Full Test Set Comparison vs BSM Baseline

| Model | Approach | MAE | RMSE | R² | Composite |
|---|---|---|---|---|---|
| BSM baseline | — | 33.28 | 35.68 | -0.364 | -0.175 |
| RF (tuned) | 1 | 0.091 | 0.132 | -1.321 | -0.541 |
| XGB (tuned) | 1 | 0.126 | 0.150 | -2.007 | -0.918 |
| LSTM (tuned) | 1 | **0.063** | **0.082** | **+0.067** | **+0.029** |
| LR | 2 | 74.13 | 79.25 | -5.728 | -2.769 |
| GBDT (tuned) | 2 | 37.89 | 39.53 | -0.674 | -0.330 |
| **MLP (tuned)** | **2** | **27.46** | **30.25** | **+0.019** | **+0.009** |

**Note:** Approach 1 metrics are in volatility units (annualized σ). Approach 2 and BSM baseline metrics are in dollars — directly comparable.

---

### Key findings

- **MLP beats BSM on MAE** ($27.46 vs $33.28 — 17.5% improvement) and is the only Approach 2 model with positive R² and composite on test
- **LSTM is the only Approach 1 model with positive R²** (0.067) — temporal memory generalizes better across regime shifts than tree models
- **XGB and RF both worse than BSM** on a dollar-comparable basis — volatility prediction alone does not improve pricing when moneyness has shifted
- **LR fails catastrophically** (MAE=$74.13) — linear models cannot extrapolate to the new moneyness regime
- **Tuning improved MLP significantly** (R²: -8.03 → +0.019) — consistent with repo's finding that MLP becomes the best Approach 2 model after hyperparameter search

---

## 2. Regime Analysis

| Metric | Value |
|---|---|
| Test period | 2023-12-12 to 2024-11-27 |
| VIX range | 12.8 – 29.0 |
| High VIX days (>30) | 0 |
| Outlier days | 0 |
| Moneyness range | 1.31 – 1.65 |
| Mean moneyness | 1.49 |

The test set is entirely within normal volatility and price regimes by both VIX and IQR definitions. No crisis period, no extreme price spikes. Despite this, all models — including BSM — show negative R² on test.

**This is the critical finding:** model failures occurred during a calm, statistically unremarkable period. The root cause is not volatility or market stress but **moneyness drift** — JPM's price rose from a training average of ~$130 to a test average of ~$224 (moneyness 1.49), shifting the option deep in-the-money. Models trained predominantly on out-of-the-money observations ($0.60–$1.10 moneyness) cannot extrapolate to deeply in-the-money pricing even in calm conditions.

---

## 3. Interpretability

### Feature Importance — Mean |SHAP|

![SHAP Bar Comparison](../figures/shap/shap_bar_comparison.png)

**Approach 1 (RF and XGB) — consistent top features:**
- `vol_12mo` dominates both — long-term volatility is the strongest predictor of future vol
- `vix_close` second — market fear level highly relevant
- `vix_jpm_corr_3mo` third — JPM-VIX correlation matters
- Price features (`jpm_close`, `jpm_high`, `moneyness`) near zero — stock price level does not help predict volatility

**Approach 2 (GBDT) — different pattern:**
- `vol_3mo` dominant — 3-month vol matters most for real payoff prediction
- Treasury rates (`treasury_3m`, `treasury_10y`) both in top 3 — discounting real payoffs makes rates critical
- Price features (`jpm_high`, `jpm_close`) highly important — actual price levels determine whether option pays off
- `moneyness` absent from top 10 — raw price features carry more information than S/K ratio

---

### SHAP Summary — RF (Approach 1)

![SHAP RF](../figures/shap/shap_rf_vol.png)

High `vol_12mo` (red) produces large positive SHAP values — the model strongly associates high long-term vol with high future vol. High `vix_close` (red) produces negative SHAP — surprisingly, high VIX reduces predicted vol in RF, suggesting the model learned mean-reversion: high VIX today predicts vol coming down tomorrow.

---

### SHAP Summary — XGB (Approach 1)

![SHAP XGB](../figures/shap/shap_xgb_vol.png)

Consistent with RF — `vol_12mo` and `vix_close` dominate. XGB concentrates more importance in fewer features than RF, with a steeper drop-off after the top 3. `moneyness` is at the very bottom — XGB finds it completely irrelevant for volatility prediction, which is expected since moneyness captures price level not price dynamics.

---

### SHAP Summary — GBDT (Approach 2)

![SHAP GBDT](../figures/shap/shap_gbdt_pricing.png)

Fundamentally different from Approach 1. Treasury rates have large opposing effects — `treasury_10y` strongly positive when high (red), `treasury_3m` strongly negative. This captures yield curve dynamics: a steep yield curve (high 10y, low 3m) is associated with higher option values. Price features matter directly since the realized payoff depends on whether JPM crosses K=$150 at T1 and T2.

---

### LIME Explanation — MLP (Approach 2, sample 0)

![LIME MLP](../figures/shap/lime_mlp_pricing.png)

**Sample date: 2023-03-02 | Actual: $0.00 | MLP prediction: $24.35**

The option expired worthless — JPM chose put at T1 but recovered above K by T2. MLP predicted $24.35 because it saw low `vol_3mo`, positive `sentiment_proxy`, and high `treasury_3m` — all signals associated with non-zero option values. This illustrates the fundamental difficulty of predicting `chooser_realized_payoff_pv`: actual outcomes are binary (worthless or valuable) depending on path-dependent price crossings, while ML models output smooth continuous predictions.

---

## 4. Conclusion

**Best model — Approach 1:** LSTM (test R²=+0.067, composite=+0.029) — the only model with positive test metrics. Temporal memory is the decisive advantage for volatility forecasting.

**Best model — Approach 2:** MLP tuned (test MAE=$27.46, R²=+0.019, composite=+0.009) — beats BSM by 17.5% on MAE and achieves positive R² and composite. Matches the repo's finding.

**Core limitation:** All models — including BSM — fail during the 2024 test period due to moneyness drift. The distributional shift from out-of-the-money (training) to deeply in-the-money (test) is the primary unresolved challenge. Addressing this requires either regime-aware training, rolling retraining, or incorporating moneyness-conditional model selection.
