# Week 6 Lab Report
## Hyperparameter Tuning, Model Evaluation & Interpretability
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

---

## 0. Circular Validation Issue

During Week 6 baseline comparison, a circular validation issue was identified in Approach 2. The original target variable (`bsm_price`) was computed directly from the BSM formula using `vol_12mo`, `treasury_10y`, and `dividend_yield`. When the BSM baseline was computed using the same inputs and formula, it scored perfectly — MAE=0, RMSE=0, R²=1 — because it was comparing BSM against its own output. The moment those variables entered the target definition, any BSM comparison became tautological.

The issue was discovered in Cell 11 when the BSM baseline test returned perfect metrics. The fix was to replace the target with `chooser_realized_payoff_pv` — the discounted actual chooser payoff computed from real future JPM prices already in `features.csv`, independent of the BSM formula. This required updating `src/datasets.py` and rerunning weeks 5–6.

The impact is significant — Approach 2 errors are now much larger (MLP test MAE: $54.51 → $27.46 after tuning against a genuine target) but represent real pricing difficulty against actual market outcomes rather than formula self-consistency. Week 4 is unaffected — its MC vs analytic comparison correctly validates implementation consistency.

---

## 1. Objective

The objective of Week 6 was to optimize model hyperparameters via cross-validation, train final models on best parameters, compare ML performance against the BSM baseline, and generate interpretability analysis through SHAP and LIME.

---

## 2. Methodology & Steps

1. Configured `TimeSeriesSplit(n_splits=5)` for all cross-validation — prevents look-ahead bias by always training on past data and validating on future data.
2. Applied grid search for RF — exhaustive search over `n_estimators`, `max_depth`, `min_samples_leaf`.
3. Applied random search (20 iterations) for XGB, GBDT, MLP — faster than grid search for larger parameter spaces.
4. LSTM tuned manually — increased epochs from 50 to 100. Grid/random search not applicable due to PyTorch training loop architecture.
5. LR not tuned — OLS finds the exact optimal solution analytically.
6. Trained final models with best parameters on full training set and evaluated on test set.
7. Saved all models as pickle files to `models/`.
8. Generated SHAP TreeExplainer for RF, XGB, GBDT — exact and fast for tree models.
9. Generated LIME tabular explanation for MLP — local explanation for a single test sample.
10. Saved results to `docs/week6_results.json` and `docs/week6_model_comparison.csv`.

---

## 3. Challenges & Resolutions

**Val worse than test — Approach 2**
All Approach 2 models showed worse validation metrics than test metrics — an unusual pattern. Val period (2023) represents the post-rate-hike normalization where market dynamics were still adjusting. Test period (2024) had stable, predictable price trends despite deep in-the-money conditions. MLP in particular showed large val MAE ($34.22) vs test MAE ($27.46) — the model generalized better to the steadier 2024 regime than the transitional 2023 period.

**LSTM not tunable via grid/random search**
`TimeSeriesSplit` with GridSearchCV requires sklearn-compatible models. PyTorch LSTM uses a custom training loop incompatible with sklearn's cross-validation API. Manual tuning was the only feasible approach — epochs increased from 50 to 100, resulting in positive R² (0.067) on test for the first time.

**Regime split uninformative**
The test set (2024) contained zero high-VIX days and zero IQR-flagged outliers. Both regime dimensions returned empty high-stress buckets, confirming the test failure occurred during statistically normal market conditions — driven entirely by moneyness drift rather than volatility or price stress.

---

## 4. Limitations

**Moneyness drift — unresolved generalization failure**
JPM's price rose from a training average of ~$130 to a test average of ~$224 (moneyness 1.49), shifting the option deep in-the-money. All models, including BSM, show negative R² on test. This is not addressable through hyperparameter tuning alone — it requires either rolling retraining as market regimes shift, or regime-conditional model selection. The fundamental challenge is that the distributional gap between training (OTM) and test (deep ITM) is too large for any model trained on the historical data to bridge.

---

## 5. Results Summary

**Best model — Approach 1:** LSTM (test R²=+0.067, MAE=0.063, composite=+0.029) — only model with positive test metrics. Temporal memory is the decisive advantage for volatility forecasting across regime shifts.

**Best model — Approach 2:** MLP tuned (test MAE=$27.46, R²=+0.019, composite=+0.009) — beats BSM baseline by 17.5% on MAE and achieves positive R² and composite on test. Consistent with repo's finding that MLP becomes the best Approach 2 model after hyperparameter search.

**BSM baseline:** MAE=$33.28, R²=-0.364 against `chooser_realized_payoff_pv` — worse than predicting the mean on test.

Full comparison tables, regime analysis, SHAP and LIME plots are in the attached comparative analysis report.

---

## 6. Deliverables

- **Trained ML models** — `models/best_vol_model_lstm.pkl`, `models/best_pricing_model_mlp.pkl`
- **Comparative analysis report** — `docs/week6_comparative_analysis.md` (attached)
- **Feature importance visualizations** — `docs/shap/shap_bar_comparison.png`, `docs/shap/shap_rf_vol.png`, `docs/shap/shap_xgb_vol.png`, `docs/shap/shap_gbdt_pricing.png`, `docs/shap/lime_mlp_pricing.png`
