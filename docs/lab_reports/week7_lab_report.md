# Week 7 Lab Report
## Extended Sensitivity Analysis, Tool Framework & Real-time Integration
**Project:** Advanced Chooser Option Pricing Model  
**Date:** August 2026

---

## 0. Week 6 Visualization

### Hyperparameter Search — Best Score Trajectory

![Hyperparameter Search](../shap/hyperparameter_search.png)

Four panels showing the convergence of hyperparameter search across all tuned models:

**RF (Grid Search, top left):** 27 combinations tested exhaustively. The best score (CV MAE=0.173) was found early and remained stable — the red best-so-far line is nearly flat, indicating RF performance is insensitive to hyperparameter choice within the tested range. Most trials cluster tightly between 0.173–0.180, suggesting the model has limited room for improvement through tuning.

**XGB (Random Search, top right):** 20 random trials with clear convergence. The best-so-far line steps down three times — at trials 3, 5, and 10 — before settling at CV MAE=0.141. The spread between trials is wider than RF, confirming XGB is more sensitive to hyperparameter choice. The optimal configuration was found at trial 10 — relatively late, suggesting random search was necessary rather than grid search.

**GBDT (Random Search, bottom left):** Similar step-down pattern, best found early at trial 5 (CV MAE=14.72). Note the y-axis is in dollars — GBDT is predicting chooser price directly. Large spread between trials ($14.7–$18.2) confirms hyperparameter sensitivity. Best configuration uses shallow trees (max_depth=2) with many estimators (500) — classic GBDT setup to avoid overfitting.

**MLP (Random Search, bottom right):** Most volatile search — trial MAEs range from $19.8 to $22.7. Best found at trial 9 (CV MAE=$19.98). The step-down pattern shows two improvements at trials 3 and 9. Wider spread confirms MLP is highly sensitive to architecture and learning rate choices, justifying the random search approach.

---

## 1. Objective

The objective of Week 7 was to conduct extended sensitivity analysis of the BSM model under extreme market scenarios, quantify feature importance via SHAP for both pricing approaches, build the Streamlit pricing tool prototype, and implement real-time data integration.

---

## 2. Methodology & Steps

1. Tested extreme scenarios on Rubinstein chooser using two baselines — paper parameters (August 2021) and live panel (December 2024).
2. Applied shocks: σ×1.5, r+200bps, and both combined.
3. Computed SHAP on RF (Approach 1) — focused on VIX and sentiment feature contributions.
4. Trained a GBDT on `chooser_realized_payoff_pv` target for pricing-specific SHAP.
5. Built Streamlit tool in `src/app.py` — BSM pricing, sensitivity tabs, model benchmark table.
6. Added live yfinance data fetch with graceful fallback for rate-limited networks.
7. Built `src/collect_sentiment.py` — collects JPM sentiment from Alpha Vantage incrementally, skipping already-collected months, respecting 25 requests/day free tier limit. First batch collected 2018-01 to 2019-08.

---

## 3. Challenges & Resolutions

**yfinance rate limit on local network**
Live JPM and VIX data fetch fails on rate-limited networks. The `try/except` block in `fetch_live_data()` catches all exceptions and returns `None` — the app falls back to manual inputs with a sidebar caption. No crash, no error message shown to user.

---

## 4. Limitations

**Sentiment proxy still VIX-derived**
`collect_sentiment.py` is collecting real Alpha Vantage sentiment scores but requires ~5 daily runs to complete 2018–2024 coverage. Until complete, `sentiment_proxy` remains in the feature set. SHAP confirms it contributes negligibly (mean |SHAP|=0.006 for vol, 0.196 for pricing) — real sentiment may improve results marginally but is not expected to be transformative.

**GBDT trained for interpretability only**
The GBDT used for pricing SHAP in Cell 9 was trained with fixed hyperparameters on train+val — not optimized via cross-validation. SHAP values reflect relative feature importance, not absolute dollar contributions.

**Live data unavailable on rate-limited networks**
The Streamlit tool defaults to manual inputs when yfinance is rate-limited. Full live functionality requires deployment on a non-rate-limited environment.

---

## 5. Results Summary

Full details in `docs/markdowns/week7_sensitivity_analysis.md`.

**Extreme scenario testing:**
- Near ATM (paper params): vol dominates (+49% from σ×1.5), rates negligible (+0.13% from r+200bps)
- Deep ITM (live panel, moneyness=1.55): vol and rate effects become comparable (~3.3% each), combined shock additive (+6.2%)
- Sensitivity is regime-dependent — the paper parameters represent a special case, not the general rule

**SHAP feature analysis:**
- Approach 1 (vol prediction): `vol_12mo` dominant, VIX second (mean |SHAP|=0.096), sentiment negligible (0.006)
- Approach 2 (pricing): Treasury rates dominate, VIX third (5.034), sentiment 26x less important than VIX (0.196)
- `trading_day` = zero importance in both approaches — correctly ignored
- `moneyness` in top 5 for pricing — confirms S/K ratio matters for real payoff prediction

---

## 6. Deliverables

- **Sensitivity analysis report** — `docs/markdowns/week7_sensitivity_analysis.md`
- **Pricing tool prototype** — `src/app.py`
- **Real-time data integration** — `src/collect_sentiment.py`
