# Advanced Chooser Option Pricing Model
## Final Project Report
**Date:** August 2026

---

## 1. Background and Research Motivation

A chooser option allows the holder to decide at time $T_1$ whether the contract will become a European call or a European put, while keeping the same strike $K$ and maturity $T_2$. In textbook settings, this product can be valued using the Rubinstein (1991) closed-form framework under a set of restrictive assumptions — constant volatility, no transaction costs, and efficient markets. In practical markets, however, pricing performance is affected by changing volatility regimes, interest-rate shifts, and sentiment-related state changes.

The Black-Scholes-Merton (BSM) model, while theoretically elegant, assumes a single constant volatility parameter across the entire life of the option. This assumption is well-known to be violated in practice — volatility changes daily, spikes during crises, and mean-reverts over time. The project therefore sets a clear target: start from a theoretically sound baseline, build a data-driven enhancement path using machine learning, and deliver a usable pricing tool.

The work spans eight weeks and is organized as a complete pipeline rather than isolated experiments. The pipeline covers data collection, preprocessing, model replication, baseline validation, machine-learning extension, robustness diagnostics, sensitivity analysis, and tool delivery. The final output is not only a model comparison table but also an executable pricing prototype with a Streamlit dashboard, allowing both research interpretation and demonstration delivery.

---

## 2. Problem Definition and Practical Constraints

The primary task is to estimate chooser option value in a way that is both theoretically grounded and empirically usable. A direct supervised-learning setup based on publicly available chooser transaction prices is difficult because this data is sparse and not cleanly accessible in open channels. To preserve reproducibility and keep the evaluation consistent across milestones, the project uses a realized-proxy target — `chooser_realized_payoff_pv` — computed from actual future JPM stock prices. This choice introduces limitations, but it enables a stable model-development loop and transparent comparison between baseline and ML variants.

From a research perspective, the project addresses four practical questions:

1. Whether BSM/Rubinstein can be faithfully replicated as a baseline under modern data tooling
2. Whether ML enhancement can meaningfully reduce pricing error relative to the baseline in out-of-sample tests
3. Whether model behavior is explainable in terms of economically meaningful drivers such as volatility, rates, and sentiment
4. Whether the entire workflow can be wrapped into a demonstrable tool with near-real-time data integration

The dataset covers JPM stock from 2018 to 2024 — a period that includes the COVID-19 crash, the 2022 rate hike cycle, and a sustained bull market that pushed JPM from ~$90 to ~$232, moving the option from deep out-of-the-money to deep in-the-money.

---

## 3. Data Pipeline and Feature Construction

### 3.1 Data Sources

Three data sources are integrated:

- **Yahoo Finance** — JPM daily OHLCV, VIX index, dividend events
- **FRED** — US Treasury yields (10-year DGS10, 3-month DGS3MO) with fallback handling when the API key is unavailable
- **Alpha Vantage** — JPM news sentiment scores via the NEWS_SENTIMENT endpoint, collected incrementally over multiple days respecting the 25 requests/day free tier limit

### 3.2 Feature Engineering

After cleaning and alignment, 19 features are engineered across five categories:

**Price-based:** `jpm_close`, `jpm_high`, `jpm_low`, `jpm_volume`, `log_return`, `moneyness` (S/K)

**Volatility:** `vol_1mo` (21-day), `vol_3mo` (63-day), `vol_12mo` (252-day), `high_low_range_pct`, `volume_ma_1mo`

**VIX and correlation:** `vix_close`, `vix_jpm_corr_3mo`

**Rates:** `treasury_10y`, `treasury_3m`, `treasury_momentum_1mo`, `dividend_yield`

**Sentiment:** `sentiment_score` (real Alpha Vantage, when available), `sentiment_proxy` (1 - normalized VIX, fallback)

### 3.3 Pipeline Design

The preprocessing pipeline enforces strict causality — no look-ahead bias. Key design decisions include:

- Equity prices are never interpolated — missing prices indicate non-trading days
- Treasury rates are forward-filled only, never backward-filled
- The `trading_day` flag is created before any filling
- A `safe_save` guard prevents overwriting existing data with empty API responses
- Sentiment forward-fill is capped at 5 trading days to prevent single scores propagating for weeks

### 3.4 Real Sentiment Finding

84 months of Alpha Vantage sentiment scores were collected (2018–2024). SHAP analysis revealed that `sentiment_score` contributes mean |SHAP| = 0.0004 for volatility prediction and 0.075 for pricing — lower than the VIX proxy in both cases. Daily averaging of news articles loses information content, and VIX already captures market-wide sentiment more efficiently. This is documented as a negative result — real sentiment does not improve model performance over the proxy.

---

## 4. BSM Baseline

### 4.1 Implementation

The Rubinstein (1991) closed-form chooser pricing formula is implemented alongside a Monte Carlo simulator (10,000 paths, seed=42). The paper's parameters (S₀=$156.70, K=$150, r=0.15%, σ=28.2%, q=2.33%, T1=0.5yr, T2=1.0yr) are replicated exactly, producing:

| Method | Price ($) |
|---|---|
| Rubinstein analytic | 29.13 |
| Monte Carlo | 28.70 |
| Relative error | 1.48% |

Both methods confirm: Chooser < Straddle ($34.06), Chooser > Call ($18.69), Chooser > Put ($15.37)

### 4.2 Baseline Evaluation

BSM is evaluated against `chooser_realized_payoff_pv` across 2018–2024:

| Metric | Value |
|---|---|
| MAE ($) | 32.95 |
| RMSE ($) | 35.46 |
| R² | -0.302 |

R² < 0 means BSM performs worse than simply predicting the mean realized payoff — confirming significant pricing limitations against real market outcomes.

### 4.3 Price Trends

![Price Trends](../../figures/price_trends.png)

JPM's sustained rise above the strike K=$150 from 2023 onward shifted the option deep in-the-money, pushing BSM chooser prices to $70–90. This chart illustrates the core challenge of the project — the training period (2018–2022) was predominantly out-of-the-money while the test period (2024) was deep in-the-money, creating a regime the models had never seen. The U-shaped chooser price pattern confirms the moneyness analysis: price is highest when JPM is far from K in either direction and lowest when near ATM (~2021–2022).

### 4.4 Error Analysis

![Error Analysis](../../figures/error_analysis.png)

The top panel shows the daily pricing error (MC - Analytic) oscillating around zero with structured regime-dependent spikes — positive during COVID 2020 when MC variance increased under fat-tailed payoffs, and drifting slightly negative post-2020. The bottom panel shows 60-day rolling MAE rising from ~$0.15 in 2018 to ~$0.45 during COVID, dropping to near zero in mid-2021, then rising again during the 2022 rate hike cycle and toward 2024. The structured pattern confirms BSM errors are regime-dependent rather than random — directly motivating the ML enhancement approach.

---

## 5. Machine Learning Models

### 5.1 Two-Approach Architecture

Two complementary ML architectures are developed:

**Approach 1 — Volatility Prediction + BSM Pricing:** ML models (RF, XGB, LSTM) predict forward realized volatility. The predicted σ is fed into the Rubinstein formula to obtain a chooser price. This preserves BSM's financial structure while improving its key input.

**Approach 2 — End-to-End Supervised Pricing:** ML models (LR, GBDT, MLP) directly predict `chooser_realized_payoff_pv` from the 19 features, bypassing BSM entirely. This is more flexible but loses financial structure and interpretability.

### 5.2 Train/Val/Test Split

Data is split chronologically — no shuffling:

| Split | Period | Rows (Vol) | Rows (Pricing) |
|---|---|---|---|
| Train | 2018–2022 | 968 | 845 |
| Val | 2023 | 207 | 181 |
| Test | 2024 | 207 | 180 |

### 5.3 Approach 1 Results — Volatility Prediction

| Model | Val MAE | Val R² | Test MAE | Test R² |
|---|---|---|---|---|
| RF | 0.066 | -0.259 | 0.119 | -1.435 |
| XGB | 0.059 | -0.105 | 0.135 | -1.980 |
| **LSTM** | **0.077** | **-0.332** | **0.071** | **-0.213** |

LSTM is the best Approach 1 model on test — lowest MAE and closest R² to zero. Temporal memory allows it to recognize sustained market trends that tree-based models treating each day independently cannot. All models show negative R² confirming that volatility regime shift between training and test makes prediction harder than the naive mean.

### 5.4 Approach 2 Results — Direct Pricing

| Model | Val MAE ($) | Val R² | Test MAE ($) | Test R² |
|---|---|---|---|---|
| LR | 38.38 | -28.06 | 61.42 | -3.654 |
| GBDT | **23.34** | **-9.39** | **37.84** | **-0.609** |
| MLP | 29.01 | -15.29 | 50.94 | -1.826 |
| BSM baseline | — | — | 32.95 | -0.302 |

GBDT is the best Approach 2 model on test. However, no Approach 2 model beats BSM after the corrected target — GBDT test MAE ($37.84) exceeds BSM ($32.95).

### 5.5 Model Comparison

![Model Comparison](../../figures/model_comparison_bar.png)

All Approach 2 ML models lie to the right of the BSM baseline dashed line — confirming that direct pricing cannot outperform BSM on this dataset after the corrected target. The bar chart makes the gap visually clear: GBDT comes closest at $37.84 vs $32.95, while LR is furthest at $61.42.

### 5.6 Explanation for Test Failures

The fundamental cause of poor test performance is distributional shift. JPM's price rose from a training average of ~$130 to ~$224 in 2024, shifting moneyness from predominantly out-of-the-money to deep in-the-money (mean moneyness 1.49). BSM pricing behavior changes fundamentally across this boundary — OTM options are dominated by time value while ITM options are dominated by intrinsic value. Models trained on OTM observations cannot reliably extrapolate to ITM pricing. The test set contained zero high-VIX days and zero outlier days — confirming that failure was caused by moneyness drift, not market stress.

---

## 6. Hyperparameter Tuning

### 6.1 Search Methodology

| Model | Method | Trials |
|---|---|---|
| RF | Grid search | 27 combinations |
| XGB | Random search | 20 iterations |
| GBDT | Random search | 20 iterations |
| MLP | Random search | 15 iterations |
| LSTM | Manual | epochs 50→100 |
| LR | None (OLS) | — |

TimeSeriesSplit (5 folds) is used for all cross-validation — always training on past data and validating on future data to prevent look-ahead bias.

### 6.2 Best Parameters

| Model | Key Parameters | CV MAE |
|---|---|---|
| RF | max_depth=None, n_estimators=100, min_samples_leaf=1 | 0.173 |
| XGB | subsample=0.8, n_estimators=200, max_depth=4, lr=0.01 | 0.141 |
| GBDT | subsample=0.7, n_estimators=500, max_depth=2, lr=0.05 | 5.642 |
| MLP | hidden=(128,64,32), lr=0.01, alpha=0.01 | 7.630 |

### 6.3 Search Trajectory

![Hyperparameter Search](../../figures/shap/hyperparameter_search.png)

Each panel shows individual trial MAEs (blue dots) and the running best score (red line). RF grid search found the optimal configuration early — the red line flattens by trial 3, indicating limited sensitivity to hyperparameter choice within the tested range. XGB random search shows three clear step-downs, with the best configuration found at trial 10. GBDT and MLP both converge rapidly within the first 5 trials, suggesting the initial random samples happened to include near-optimal configurations.

---

## 7. Interpretability

### 7.1 SHAP Analysis

SHAP TreeExplainer is applied to RF and XGB (Approach 1) and GBDT (Approach 2). A separate GBDT is trained on `chooser_realized_payoff_pv` specifically for interpretability, giving pricing-specific SHAP values independent of the tuned model.

![SHAP Bar Comparison](../../figures/shap/shap_bar_comparison.png)

The bar chart reveals fundamentally different feature importance patterns between the two approaches. Approach 1 (vol prediction) is driven almost entirely by volatility and VIX features — `vol_12mo` and `vix_close` together account for the majority of mean |SHAP|. Approach 2 (pricing) is driven by Treasury rates and price levels — because discounting real payoffs makes rates critical, and option payoff depends directly on whether JPM crosses K=$150.

**Approach 1 (RF and XGB) — top features:**
- `vol_12mo` dominates — long-term volatility is the strongest predictor of future vol
- `vix_close` second — market fear level highly relevant
- `vix_jpm_corr_3mo` third — JPM-VIX correlation matters
- Price features near zero — stock price level does not help predict volatility

**Approach 2 (GBDT) — different pattern:**
- Treasury rates (`treasury_3m`, `treasury_10y`) dominate — discounting real payoffs makes rates critical
- `vix_close` third — still important but behind rates
- Price features (`jpm_high`, `jpm_close`) important — actual price levels determine option payoff
- `sentiment_score` near bottom — mean |SHAP| = 0.075, 68x less than treasury_3m

### 7.2 SHAP Summary — RF (Approach 1)

![SHAP RF](../../figures/shap/shap_rf_vol.png)

The beeswarm plot confirms `vol_12mo` as the dominant feature — high long-term vol (red dots) produces large positive SHAP values, pushing predicted future vol up. The negative SHAP values for high `vix_close` suggest mean reversion: elevated VIX today predicts vol coming down tomorrow, consistent with VIX's known mean-reverting behavior.

### 7.3 SHAP Summary — GBDT (Approach 2)

![SHAP GBDT](../../figures/shap/shap_gbdt_pricing.png)

Treasury rates show opposing directional effects — high `treasury_10y` pushes predicted payoff upward while high `treasury_3m` pushes it downward, capturing yield curve dynamics. Price features cluster tightly near zero SHAP for most observations but show large negative spikes for `jpm_high` — consistent with high recent prices being associated with deep ITM conditions where the payoff structure differs. The overall spread is much wider than Approach 1, reflecting the difficulty of the pricing task.

### 7.4 VIX vs Sentiment

![VIX Sentiment](../../figures/shap_vix_sentiment.png)

VIX mean |SHAP| = 0.125 for volatility prediction. Sentiment mean |SHAP| = 0.0004 — 312x less important than VIX. The left panel shows VIX's nonlinear impact: near-zero SHAP during calm periods (VIX 12–20) with sharp positive spikes at VIX > 28, confirming the model learned to weight stress events heavily. The right panel shows sentiment SHAP values essentially flat at zero across the full sentiment range, confirming it carries no independent information beyond what VIX already captures.

### 7.5 LIME — MLP Single Sample

![LIME MLP](../../figures/shap/lime_mlp_pricing.png)

**Sample: 2023-03-02 | Actual: $0.00 | MLP prediction: $24.35**

The option expired worthless but MLP predicted $24.35 — a complete miss. LIME shows `vol_3mo` and `treasury_3m` as the main drivers pushing the prediction upward, while `treasury_10y` pushes it downward. This illustrates the fundamental difficulty of predicting `chooser_realized_payoff_pv` — actual outcomes are binary (worthless or valuable) depending on path-dependent price crossings, while ML produces smooth continuous predictions that cannot anticipate binary payoff events.

---

## 8. Sensitivity Analysis

### 8.1 Volatility Stress

![Vol Stress](../../figures/vol_stress.png)

The bar chart shows a near-linear relationship between volatility and chooser price — a 50% vol reduction halves the price while a 50% increase adds approximately 49%. This strong sensitivity confirms vol as the primary driver of BSM pricing, consistent with the SHAP findings for both approaches.

### 8.2 Rate Shock

![Rate Stress](../../figures/rate_stress.png)

Rate sensitivity is strikingly low near ATM — bars are nearly identical across all six scenarios, with maximum change of 0.58% from a 200bps reduction. The chart visually confirms that rate shocks have negligible impact on chooser price in the near-ATM regime, in sharp contrast to the vol stress chart above.

### 8.3 Regime Dependence Finding

Sensitivity is regime-dependent — a key finding with practical implications:

**Near ATM (paper params, S₀=$156.70, moneyness=1.04):**

| Scenario | Price ($) | Change |
|---|---|---|
| Baseline | 29.13 | — |
| σ × 1.5 | 43.45 | +49.16% |
| r + 200bps | 29.17 | +0.13% |
| Both | 43.24 | +48.43% |

**Deep ITM (live panel, S₀=$232.12, moneyness=1.55):**

| Scenario | Price ($) | Change |
|---|---|---|
| Baseline | 84.63 | — |
| σ × 1.5 | 87.49 | +3.37% |
| r + 200bps | 87.38 | +3.25% |
| Both | 89.88 | +6.20% |

Near ATM, volatility dominates entirely (×149 more sensitive than rates). Deep ITM, vol and rate effects become comparable (~3.3% each) — because intrinsic value dominates and discounting becomes the main driver of present value differences.

---

## 9. Methodological Refinements

Two methodological issues were discovered and corrected during the project, each affecting results materially.

### 9.1 Circular Validation

When building the BSM baseline comparison in Week 6, the Approach 2 target (`bsm_price`) was computed directly from the BSM formula. This meant the BSM baseline scored MAE=0, RMSE=0, R²=1 — comparing BSM against its own output. The issue was discovered when the baseline comparison cell returned perfect metrics. The target was replaced with `chooser_realized_payoff_pv` — the discounted actual chooser payoff from real future JPM prices, independent of any formula. This is a genuine market-proxy target that gives the comparison real meaning. The correction changed all Approach 2 results materially and led to the honest finding that no Approach 2 model beats BSM after correction.

### 9.2 Real Sentiment — A Negative Result

After collecting 84 months of Alpha Vantage sentiment scores (a multi-day effort due to the 25 requests/day API limit), SHAP analysis showed that real sentiment contributed less than the VIX proxy in both approaches. Mean |SHAP| = 0.0004 for volatility prediction vs 0.006 for the proxy — 15x lower. For pricing, 0.075 vs 0.196 — 2.6x lower. The finding is that daily averaged news sentiment is too noisy to add independent signal beyond what VIX already captures. This is documented as a genuine negative result rather than suppressed.

---

## 10. Pricing Tool

A Streamlit pricing tool (`src/app.py`) is delivered with the following functionality:

**BSM Pricing section:**
- Call, put, chooser (Rubinstein), and straddle prices
- Monte Carlo 95% confidence interval: BSM chooser ± 1.96 × SE (1,000 paths)

**Sensitivity Analysis section:**
- Volatility stress tab — chooser price across σ range
- Rate shock tab — chooser price across r range
- Price trends tab — JPM and BSM chooser price 2018–2024

**Model Performance Benchmark section:**
- Full comparison table (MAE, RMSE, R² for all models vs BSM)
- MAE bar chart — visual comparison of Approach 2 models vs BSM baseline

**ML Predictions section:**
- LSTM vol prediction → BSM chooser price (Approach 1)
- GBDT direct pricing with 95% margin ±1.96 × test RMSE (Approach 2)
- Advanced ML feature expander in sidebar with defaults from last available data

Live data: JPM and VIX fetched via yfinance with 5-minute cache and graceful fallback when rate-limited. All metrics load automatically from `results/week6_results.json` — no hardcoding required.

---

## 11. Limitations and Future Work

### Limitations

**Proxy target:** `chooser_realized_payoff_pv` is computed from historical JPM prices — not real chooser option transaction prices. Results measure model accuracy against a realized payoff proxy, not actual market prices.

**Moneyness drift:** JPM rose from ~$90 in 2018 to ~$232 in 2024, moving the option from deep OTM to deep ITM. No Approach 2 model generalizes across this regime shift. This is a fundamental challenge — not addressable through hyperparameter tuning alone.

**Sentiment signal:** 84 months of real news sentiment were collected but contribute negligible SHAP importance. Daily averaging of multiple articles loses information content. Sentence-level or event-driven sentiment may perform better.

**Single underlying:** All findings are specific to JPM 2018–2024. Generalizability to other underlyings or time periods is untested.

### Future Work

- **Rolling retraining** — retrain models quarterly as new data arrives, addressing moneyness drift
- **Event-driven sentiment** — use individual article scores or intraday sentiment rather than daily averages
- **Real options data** — replace proxy target with actual CME or OTC chooser transaction prices when available
- **Regime-conditional models** — train separate models for OTM and ITM regimes
- **Walk-forward validation** — expanding window retraining for more realistic out-of-sample evaluation

---

## *References*

Anthropic. (2026). Claude [Large language model]. https://www.anthropic.com

Bakshi, G., Cao, C., & Chen, Z. (1997). Empirical performance of alternative option pricing models. *Journal of Finance*, 52(5), 2003–2049.

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.

hmit0506. (2026). *chooser-option-pricing-ml*. GitHub. https://github.com/hmit0506/chooser-option-pricing-ml

Huang, Z., Wang, X., & Wan, W. (2021). Exploration of JPMorgan chooser option pricing. *BCP Business & Management*.

Hull, J. C., & White, A. (1987). The pricing of options on assets with stochastic volatilities. *Journal of Finance*, 42(2), 281–300.

Rubinstein, M. (1991). Pay now, choose later. *Risk*, 4(2), 13.
