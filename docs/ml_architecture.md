# ML Architecture Design Document
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

---

## 1. Objectives

Week 5 extends the BSM baseline by:

1. Designing two complementary ML architectures for chooser option pricing.
2. Preparing time-series-aware feature datasets (70% / 15% / 15%) without look-ahead bias.
3. Implementing initial ML model frameworks for both approaches.

---

## 2. Two-Approach Architecture

### 2.1 Approach 1 — ML Volatility Forecasting + BSM Pricing

**Idea:** Keep the financial structure of BSM but replace the constant volatility assumption with a learned, time-varying volatility forecast.

**Target:** `target_rv_fwd` — forward realized volatility over the next 21 trading days, annualized by √252:

$$\sigma_{\text{real}} = \sqrt{252} \cdot \text{stdev}\big(\log S_{t+i} - \log S_{t+i-1}\big)_{i=1,\dots,21}$$

**Features at time t (no look-ahead):**
- Price-based: `jpm_close`, `jpm_high`, `jpm_low`, `jpm_volume`, `log_return`, `moneyness`
- Volatility: `vol_1mo`, `vol_3mo`, `vol_12mo`, `high_low_range_pct`
- Volume: `volume_ma_1mo`
- Dividend: `dividend_yield`
- VIX: `vix_close`, `vix_jpm_corr_3mo`
- Rates: `treasury_10y`, `treasury_3m`, `treasury_momentum_1mo`
- Sentiment: `sentiment_proxy`
- Regime: `trading_day`

**Model families:**
- Random Forest Regressor (`train_rf_vol`)
- XGBoosting Regressor (`train_xgb_vol`)
- LSTM — PyTorch, sliding window of 21 trading days (`train_lstm_vol`)

**Pricing step:** Feed predicted σ̂(t) into Rubinstein (1991) closed-form:

$$\text{chooser\_price}(t) = f_{\text{Rubinstein}}\big(S_t, K, r_t, q_t, \hat{\sigma}(t), T_1, T_2\big)$$

---

### 2.2 Approach 2 — End-to-End Supervised Pricing

**Idea:** Let an ML model learn the full mapping from features to chooser price directly, without imposing the BSM functional form.

**Target:** BSM chooser price computed using `vol_12mo` — `rubinstein_chooser(S, K, r, q, vol_12mo, T1, T2)`

**Features at time t:** Same 19 features as Approach 1.

**Model families:**
- Linear Regression (`train_linear_pricing`) — sanity-check baseline
- Gradient Boosted Trees (`train_gb_pricing`) — non-linear tree model
- MLP (`train_mlp_pricing`) — 2-layer neural network (64, 32), ReLU, early stopping, target scaling

**Evaluation:** Compare ML predictions vs BSM baseline from Week 4 using MAE, RMSE, R².

---

## 3. Feature Preparation & Time-Series Split

### Dataset
- Source: `data/processed/features.csv`
- Rows: 1,618 (trading days, 2018-06-26 to 2024-11-27)
- Columns: 30 (19 model features + raw data + flags + target)
- Implementation: `src/datasets.py`

### Time-Series Split (70% / 15% / 15%)

| Split | Rows | Date Range |
|---|---|---|
| Train | 1,132 | 2018-06-26 to 2022-12-21 |
| Validation | 242 | 2022-12-22 to 2023-12-11 |
| Test | 244 | 2023-12-12 to 2024-11-27 |

Split is strictly chronological — no shuffling. Prevents look-ahead bias in both training and feature construction.

---

## 4. Model Frameworks

### Volatility Models — `src/vol_models.py`

| Function | Description |
|---|---|
| `train_rf_vol` | Random Forest volatility forecaster |
| `train_gb_vol` | Gradient Boosting volatility forecaster |
| `train_lstm_vol` | PyTorch LSTM, 21-day sliding window |
| `predict_lstm` | LSTM inference helper |
| `train_and_evaluate_vol_model` | Unified wrapper returning val and test metrics |

### Pricing Models — `src/pricing_models.py`

| Function | Description |
|---|---|
| `train_linear_pricing` | Linear Regression baseline |
| `train_gb_pricing` | Gradient Boosting end-to-end pricer |
| `train_mlp_pricing` | MLP with target scaling and early stopping |
| `train_and_evaluate_pricing_model` | Unified wrapper returning val and test metrics |

---

## 5. Evaluation Plan

### Metrics
- MAE, RMSE, R² on both validation and test sets

### Regime Splits
- High VIX (>30) vs Low VIX (≤30)
- Outlier days vs Normal days

### Baseline Comparison
All ML models compared against BSM baseline established in Week 4:
- BSM baseline MAE ≈ $0.20, RMSE ≈ $0.28, R² ≈ 0.9997 (MC vs analytic)
- Improvement computed as `(baseline_metric - ml_metric) / baseline_metric × 100%`
- Full comparison deferred to Week 6 hyperparameter tuning and model selection
