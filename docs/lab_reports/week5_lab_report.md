# Week 5 Lab Report
## Machine Learning Model Frameworks
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

---

## 0. Week 4 Visualizations

### JPM Close Price vs VIX (2018–2024)

![JPM vs VIX](../jpm_vix.png)

JPM's price shows a general upward trend across 2018–2024, interrupted by two major drawdowns — COVID-19 in March 2020 and the 2022 rate hike cycle. VIX spikes correspond directly to these periods, confirming its role as a market fear gauge.

### Rolling Volatility & Sentiment Proxy (2018–2024)

![Rolling Features](../rolling_features.png)

The three volatility measures (1-month, 3-month, 12-month) show distinct regime changes — the COVID spike in 2020 is captured most sharply by `vol_1mo`, while `vol_12mo` smooths over shorter shocks. The sentiment proxy moves inversely to VIX by construction, reflecting calm periods as high scores and fear periods as low scores.

### Feature Distributions

![Distributions](../distributions.png)

Log returns are approximately normally distributed around zero — consistent with BSM's lognormality assumption, though slight fat tails are visible. The 1-month rolling volatility distribution is right-skewed, reflecting occasional extreme volatility regimes.

---

## 1. Objective

The objective of Week 5 was to design and implement two complementary ML architectures for chooser option pricing, prepare time-series-aware feature datasets, and build initial model frameworks for both approaches.

---

## 2. Methodology & Steps

1. Defined two ML approaches — Approach 1 (ML volatility prediction + BSM pricing) and Approach 2 (end-to-end supervised pricing).
2. Built `src/datasets.py` — centralizes feature set definition, target generation, and time-series splitting.
3. Split dataset chronologically 70/15/15 — train 2018–2022, val 2023, test 2024.
4. Implemented Approach 1 models in `src/vol_models.py` — RF, XGBoost, LSTM (PyTorch).
5. Implemented Approach 2 models in `src/pricing_models.py` — Linear Regression, GBDT, MLP.
6. Added unified wrappers `train_and_evaluate_vol_model` and `train_and_evaluate_pricing_model` returning val and test metrics in one call.
7. Added `moneyness` (S/K) as a feature to capture the option's in/out-of-the-money regime.
8. Resolved XGBoost kernel crash — set `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` at notebook startup to prevent OpenMP library conflicts between XGBoost and PyTorch on Mac ARM.

---

## 3. Challenges & Resolutions

**Model interpretability**
A key challenge throughout week 5 was the difficulty of fully understanding why each model produced its predictions. RF, XGBoost, GBDT and MLP are to varying degrees black box functions — they transform inputs into outputs through complex internal mechanisms that are not directly interpretable. While the predictions can be evaluated, the reasoning behind individual decisions remains opaque. This limits confidence in the models and will be partially addressed through SHAP analysis in later weeks.

**XGBoost kernel crash**
XGBoost and PyTorch both ship their own copy of `libomp`. On Mac ARM (Apple Silicon) these conflict at the C++ level, crashing the Jupyter kernel. Setting `KMP_DUPLICATE_LIB_OK=TRUE` allows duplicate OpenMP libraries and `OMP_NUM_THREADS=1` limits threading conflicts. Both environment variables must be set before any imports.

**Regime shift — test set failure**
All Approach 2 models failed on the test set (2024). JPM's price rose from ~$130 in training to ~$230 in 2024, moving the option deep in-the-money. Models trained on 2018–2022 data had never seen this moneyness regime. Adding `moneyness` as a feature partially addresses this but does not fully resolve the generalization problem.

---

## 4. Limitations

**Approach 1 — Negative R² on validation**
All three vol models show negative R² on validation. Models predict around the wrong mean — they learned high-volatility patterns from 2018–2022 (including COVID) but validation (2023) has a lower volatility regime. LSTM partially mitigates this through temporal memory.

**Approach 2 — BSM price as target**
The Approach 2 target is BSM's own price using `vol_12mo` — not real market prices. ML models are learning to replicate BSM rather than learn real market behavior. This explains good val performance but complete test failure — the model learned BSM's formula, not the market's dynamics.

**No real market prices**
Both approaches are limited by the absence of real chooser option transaction prices. Validation against realized proxy prices would provide more meaningful error metrics.

---

## 5. Results

### Approach Comparison

**Idea and Target**

- **Approach 1:** The idea is to replace BSM's constant volatility assumption with a learned, time-varying forecast. Since the goal is to learn σ, the target is forward realized volatility (`target_rv_fwd`) — the actual volatility that occurred over the next 21 trading days. σ is directly observable and financially meaningful: a prediction of 25% annualized volatility can be validated against VIX or historical realized vol, and plugged directly into the Rubinstein formula to obtain a chooser price.
  - Models: RF, XGBoost, LSTM

- **Approach 2:** The idea is to bypass BSM entirely and let ML learn the full mapping from market features to chooser price. Since the goal is to price directly, the target is BSM's own chooser price computed using `vol_12mo`. The model is therefore learning to replicate a formula — within the training distribution this works well, but outside it the model extrapolates blindly with no financial anchor.
  - Models: Linear Regression, GBDT, MLP

---

**Structure and Interpretability**

- **Approach 1:** BSM's mathematical structure is fully preserved — only σ is replaced by the ML prediction. This means all BSM constraints remain intact: put-call parity holds, moneyness sensitivity is correct, and the price is always financially reasonable. Since σ is preserved as the intermediate output, the model remains interpretable — a trader can inspect the predicted volatility, assess whether it is plausible, and trace any pricing error back to the σ estimate.

- **Approach 2:** No financial structure is imposed — ML learns the pricing function from scratch. Since there is no intermediate interpretable quantity, the output price has no financial anchor. In unseen regimes the model can produce prices that violate basic financial constraints, with no mechanism to detect or correct this. The black box nature is most apparent on the test set where all models fail severely without any principled bound on their errors.

---

**Generalization**

- Approach 1 generalizes better across regime shifts. Even when σ prediction is imperfect, BSM constrains the final price to financially reasonable values — it cannot produce negative prices or violate put-call parity. The worst Approach 1 test result (XGB R²=-3.06) is less catastrophic than the worst Approach 2 result (LR R²=-15.8) because BSM acts as a structural floor.
- Approach 2 fails more severely on test. Without financial structure, errors compound without bound when the model encounters an unseen moneyness regime. The gap between val and test performance is much larger for Approach 2 — GBDT goes from R²=0.777 on val to R²=-2.29 on test, a collapse of more than 3 R² points.

---

**Failure Mode**

- **Approach 1:** Volatility regime shift. The training period (2018–2022) includes COVID's extreme vol spike — models learned to associate certain feature patterns with high volatility. The val/test period (2023–2024) has structurally lower volatility, causing all models to systematically overpredict σ, yielding negative R².
- **Approach 2:** Moneyness drift. JPM's price rose from a training average of ~$130 to ~$230 in 2024, shifting the option from predominantly out-of-the-money to deep in-the-money. BSM's pricing behavior changes fundamentally across this boundary — out-of-the-money options are dominated by time value while in-the-money options are dominated by intrinsic value. Models trained on one regime cannot extrapolate to the other.

---

### Approach 1 — Volatility Prediction

| Model | Set | MAE | RMSE | R² | Composite |
|---|---|---|---|---|---|
| RF | val | 0.0737 | 0.0911 | -0.419 | -0.187 |
| RF | test | 0.0855 | 0.1264 | -1.142 | -0.461 |
| XGB | val | 0.0816 | 0.1056 | -0.906 | -0.395 |
| XGB | test | 0.1492 | 0.1739 | -3.058 | -1.412 |
| LSTM | val | **0.0781** | **0.0899** | **-0.272** | **-0.126** |
| LSTM | test | **0.0666** | **0.0870** | **-0.057** | **-0.025** |

LSTM outperforms on both val and test — its temporal memory allows it to recognize sustained market trends rather than treating each day independently. XGB performs worst on test — its large RMSE/MAE ratio reveals catastrophic individual errors that compound its negative R², reflected in the most negative composite score (-1.412). All models show negative R² and composite — a direct consequence of the volatility regime shift between training and validation.

Since σ is the predicted quantity, errors are financially interpretable: an MAE of 0.067 means the model's annualized volatility prediction is off by 6.7 percentage points on average. This is non-trivial but bounded — the BSM formula will translate this into a bounded pricing error.

---

### Approach 2 — Direct Pricing

| Model | Set | MAE ($) | RMSE ($) | R² | Composite |
|---|---|---|---|---|---|
| LR | val | 3.39 | 5.06 | -0.364 | -0.146 |
| LR | test | 71.68 | 79.03 | -15.798 | -7.514 |
| GBDT | val | **1.64** | **2.05** | **0.777** | **0.346** |
| GBDT | test | 29.57 | 34.96 | -2.288 | -1.049 |
| MLP | val | 2.62 | 3.12 | 0.483 | 0.220 |
| MLP | test | 54.51 | 57.95 | -8.033 | -3.894 |

GBDT achieves the best validation performance — the only model with a positive composite score on val (0.346), confirming it is genuinely useful within the training distribution. However all models fail completely on the test set. LR is worst (composite -7.514) — its inability to extrapolate to the new moneyness regime produces errors larger than the option price itself. The large gap between val and test composite scores across all models confirms the regime shift is the root cause, not model design.

Unlike Approach 1, errors here cannot be traced back to any intermediate financial quantity — the black box nature means a composite of -1.049 for GBDT on test has no actionable financial interpretation.

---

### General Explanation for Failures

The fundamental cause of poor test performance across both approaches is **distributional shift** — the statistical properties of the test set differ materially from the training set. JPM's price rose from a training average of ~$130 to ~$230 in 2024, shifting moneyness from predominantly out-of-the-money to deep in-the-money. BSM's pricing behavior changes fundamentally across moneyness regimes — out-of-the-money options are dominated by time value while in-the-money options are dominated by intrinsic value. ML models trained predominantly on out-of-the-money observations cannot reliably extrapolate to the in-the-money regime, even with `moneyness` included as a feature.

---

## 6. Deliverables

- **`src/datasets.py`** — feature preparation and time-series splits
- **`src/vol_models.py`** — RF, XGBoost, LSTM for Approach 1
- **`src/pricing_models.py`** — LR, GBDT, MLP for Approach 2
- **`notebooks/week5_ml_models.ipynb`** — attached
- **`docs/week5_ml_architecture.md`** — attached

---

## Appendix — Metric Definitions

**MAE (Mean Absolute Error)**  
Average size of errors regardless of direction. Most intuitive metric — an MAE of $1.64 means predictions are off by $1.64 on average. Treats all errors equally regardless of size. Answers: *how wrong am I on average?*

**RMSE (Root Mean Squared Error)**  
Same as MAE but squares errors before averaging — large errors are penalized disproportionately more than small ones. RMSE ≥ MAE always. A large gap between RMSE and MAE reveals occasional catastrophic mispricings hidden behind a reasonable average. Answers: *are there large individual errors that matter for risk management?*

**R² (Coefficient of Determination)**  
Measures direction and magnitude of model usefulness relative to simply predicting the mean every time. Positive means the model is better than guessing the mean; negative means it is worse. Magnitude indicates how much better or worse, on a normalized scale where 0 = mean prediction and 1 = perfect. Scale-free — directly comparable across Approach 1 (vol units) and Approach 2 (dollar units). Answers: *is the model actually learning something useful?*

**Composite Score**  
$$\text{composite} = \frac{R^2}{1 + RMSE/MAE}$$  
Combines R² with the RMSE/MAE ratio — penalizes models that have both poor explanatory power and catastrophic individual errors. Positive means genuinely useful; negative means worse than the mean. The RMSE/MAE ratio acts as a denominator penalty — a model with uniform small errors (RMSE ≈ MAE) is penalized less than one with occasional large errors (RMSE >> MAE). Answers: *how useful is this model accounting for both systematic and catastrophic errors?*
