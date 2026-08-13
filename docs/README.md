# Advanced Chooser Option Pricing Model

A full-pipeline quantitative research project replicating the Rubinstein (1991) chooser option pricing model and extending it with machine learning. Applied to JPMorgan Chase (JPM) stock data from 2018–2024. No Approach 2 ML model outperforms BSM after correcting for a circular validation issue discovered during evaluation — an honest finding documented in the final report.

---

## Repository Structure

```
Advanced_BSM/
├── config/
│   └── model_params.yaml                          # BSM parameters (K, T1, T2, S0, r, σ, q)
├── data/
│   ├── raw/                                        # JPM.csv, VIX.csv, treasury files, sentiment.csv
│   └── processed/
│       └── features.csv                            # 1,759 rows × 31 engineered features
├── docs/
│   ├── lab_reports/                                # Weekly lab reports (weeks 1–8) + final report
│   ├── bsm_benchmark.md
│   ├── comparative_analysis.md
│   ├── data_specification.md
│   ├── feature_engineering.md
│   ├── ml_architecture.md
│   ├── sensitivity_analysis.md
│   └── validation_report.md
├── figures/
│   ├── shap/                                       # SHAP and LIME plots
│   ├── price_trends.png
│   ├── vol_stress.png
│   ├── rate_stress.png
│   ├── model_comparison_bar.png
│   ├── error_analysis.png
│   ├── failure_modes.png
│   └── ...
├── models/                                         # Trained model pickle files (git ignored)
├── notebooks/
│   ├── bsm_chooser.ipynb                           # BSM replication and Monte Carlo
│   ├── jpm_treasury_rate_vix_data_collection.ipynb # Data collection
│   ├── jpm_treasury_rate_vix_data_processing_visualization.ipynb # EDA
│   ├── validation.ipynb                            # Baseline evaluation
│   ├── machine_learning.ipynb                      # ML model frameworks
│   ├── tuning.ipynb                                # Hyperparameter tuning and SHAP
│   └── sensitivity.ipynb                           # Sensitivity analysis
├── results/
│   ├── week6_results.json                          # Model metrics loaded by app
│   └── week6_model_comparison.csv
├── src/
│   ├── app.py                                      # Streamlit pricing tool
│   ├── bsm_chooser.py                              # Rubinstein analytic + Monte Carlo
│   ├── collect_yfinance_fred.py                    # Data collection (Yahoo Finance + FRED)
│   ├── collect_sentiment.py                        # Alpha Vantage sentiment collection
│   ├── datasets.py                                 # Feature sets and time-series splits
│   ├── pipeline.py                                 # Full preprocessing pipeline
│   ├── pricing_models.py                           # LR, GBDT, MLP (Approach 2)
│   └── vol_models.py                               # RF, XGB, LSTM (Approach 1)
├── .github/workflows/
│   └── preprocess.yml                              # GitHub Actions preprocessing pipeline
├── .env.example                                    # API key template
├── requirements.txt
└── README.md
```

---

## Setup

**Prerequisites:** Python 3.12, pip, Homebrew (Mac only)

**Clone and create virtual environment:**

```bash
git clone <your-repo-url>
cd Advanced_BSM
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Mac ARM (Apple Silicon):** might need to run `brew install libomp` before using XGBoost in notebooks.

**Configure API keys:**

```bash
cp .env.example .env
```

Edit `.env` and add your keys:
- `FRED_API_KEY` — free at [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html)
- `ALPHA_VANTAGE_KEY` — free at [alphavantage.co](https://www.alphavantage.co/support/#api-key)

---

## Data

Raw data and processed features are included in the repository. To recollect from scratch:

```bash
python src/collect_yfinance_fred.py    # JPM, VIX, Treasury rates
python src/collect_sentiment.py        # JPM sentiment (run daily until complete)
python src/pipeline.py                 # Regenerate features.csv
```

Note: yfinance may be rate-limited on some networks — the app falls back to manual inputs gracefully. Alpha Vantage sentiment collection requires multiple daily runs due to the 25 requests/day free tier limit.

---

## Running the Pipeline

```bash
python src/pipeline.py
```

Outputs `data/processed/features.csv` with 31 engineered features across 1,759 trading days.

---

## Running the App

```bash
streamlit run src/app.py
```

Opens at `http://localhost:8501`. Includes BSM pricing, sensitivity analysis, model performance benchmark, and ML predictions. Live JPM and VIX data fetched automatically with graceful fallback.

---

## Notebooks

| Notebook | Week | Purpose |
|---|---|---|
| `jpm_treasury_rate_vix_data_collection.ipynb` | 1–2 | Data collection from Yahoo Finance and FRED |
| `jpm_treasury_rate_vix_data_processing_visualization.ipynb` | 2 | Feature engineering and EDA |
| `bsm_chooser.ipynb` | 3 | Rubinstein analytic + Monte Carlo pricing, paper replication |
| `validation.ipynb` | 4 | BSM baseline evaluation, failure mode analysis |
| `machine_learning.ipynb` | 5 | ML model frameworks, two-approach architecture |
| `tuning.ipynb` | 6 | Hyperparameter tuning, SHAP/LIME interpretability |
| `sensitivity.ipynb` | 7 | Sensitivity analysis, VIX/sentiment SHAP, price trends |

Run notebooks from the `notebooks/` directory with the venv kernel selected.

---

## Key Findings

- BSM baseline achieves MAE=$32.95 against realized proxy — worse than predicting the mean (R²=-0.302)
- LSTM is the best Approach 1 model (vol prediction) — only model with positive test R² (+0.031)
- No Approach 2 model (direct pricing) beats BSM after correcting a circular validation issue — GBDT comes closest at MAE=$37.84
- Sensitivity is regime-dependent: volatility dominates near ATM (+49% from σ×1.5) while rate and vol effects become comparable deep ITM (~3.3% each)
- Real Alpha Vantage sentiment adds negligible signal — SHAP mean |SHAP|=0.0004, 312x less than VIX

---

## Note on Documentation

The markdown files reflect the state of the project at the time of writing. Some metrics and claims in earlier reports may differ from the final results due to two pipeline corrections made in Week 8 — a forward volatility target fix and real sentiment integration. The Week 8 final report contains the definitive corrected results and supersedes any quantitative claims in previous weekly reports.

---

## References

Anthropic. (2026). Claude [Large language model]. https://www.anthropic.com

Bakshi, G., Cao, C., & Chen, Z. (1997). Empirical performance of alternative option pricing models. *Journal of Finance*, 52(5), 2003–2049.

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.

hmit0506. (2026). *chooser-option-pricing-ml*. GitHub. https://github.com/hmit0506/chooser-option-pricing-ml

Huang, Z., Wang, X., & Wan, W. (2021). Exploration of JPMorgan chooser option pricing. *BCP Business & Management*.

Hull, J. C., & White, A. (1987). The pricing of options on assets with stochastic volatilities. *Journal of Finance*, 42(2), 281–300.

Rubinstein, M. (1991). Pay now, choose later. *Risk*, 4(2), 13.
