# Week 2 Lab Report
## Data Preprocessing & Feature Engineering
**Project:** Advanced Chooser Option Pricing Model   
**Date:** July 2026

---

## Objective

The objective of Week 2 was to transform the raw dataset collected in Week 1 into a clean, feature-rich dataset ready for BSM modeling and ML training. This involved merging all data sources onto a unified index, handling missing values, engineering financial features, and packaging the pipeline into a standalone automated script.

---

## Methodology & Steps

1. All raw datasets were reindexed onto a full calendar date range (2018-01-01 to 2024-12-31), producing a 2,557-row merged dataframe. The full calendar index was chosen to accommodate future sentiment data which covers all calendar days.
2. Treasury rates were forward-filled (`ffill`) across non-trading days — causal and appropriate for slow-moving BSM inputs. No backward fill (`bfill`) was used anywhere to prevent look-ahead bias.
3. Equity prices (JPM OHLCV, VIX) were intentionally left as NaN on non-trading days. Interpolating prices across weekends fabricates returns and biases volatility estimates downward.
4. A `trading_day` flag was created before any filling to distinguish genuine observations from filled values.
5. Outliers were flagged using the IQR method (factor=1.5) on raw price columns. Flagging was chosen over winsorization or removal to preserve genuine market events for ML training.
6. All price-derived features were computed on trading days only and annualized using √252 (BSM convention). Treasury and sentiment features were computed on the full calendar index since they are reported daily.
7. A forward-looking target variable `target_rv_fwd` was added — realized volatility over the next 21 trading days, strictly separated from features and used exclusively as the ML prediction label in weeks 5–6.
8. All preprocessing and feature engineering logic was packaged into `src/pipeline.py` and automated via GitHub Actions.

API keys are stored in `.env` locally and passed via GitHub Secrets in the automated workflow.

---

## Challenges & Resolutions

**Sentiment proxy — IV limitations**
The project documentation instructs the use of a normalized VIX proxy for sentiment. This proxy violates the exclusion restriction required for a valid instrument — VIX directly enters the BSM model as a volatility measure, making it an invalid instrument in the strict econometric sense. Empirically, on November 6 2024 following the US presidential election, JPM surged 10.9% on sector-specific optimism while the proxy reported 0.83 — reflecting low market-wide VIX rather than the directional narrative driving JPM's move. The proxy is retained solely to satisfy the ≥10 feature milestone and will be replaced by actual news sentiment scores before ML training in week 5.

**AI usage**
The inclusion of a forward-looking target variable (`target_rv_fwd`) and the methodology of pipeline automation via GitHub Actions were completed through AI assistance. These concepts were not independently derived and will require further study to fully internalize before weeks 5–6.

---

## Deliverables

**Processed dataset** — `data/processed/features.csv`  
1,760 rows × 29 columns (trading days only, 2018-01-03 to 2024-12-31). Columns: `treasury_10y`, `treasury_3m`, `jpm_open`, `jpm_high`, `jpm_low`, `jpm_close`, `jpm_volume`, `vix_close`, `jpm_dividends`, `trading_day`, `jpm_close_outlier`, `jpm_open_outlier`, `jpm_high_outlier`, `jpm_low_outlier`, `jpm_volume_outlier`, `vix_close_outlier`, `treasury_10y_outlier`, `treasury_3m_outlier`, `log_return`, `vol_1mo`, `vol_3mo`, `vol_12mo`, `volume_ma_1mo`, `high_low_range_pct`, `dividend_yield`, `vix_jpm_corr_3mo`, `treasury_momentum_1mo`, `sentiment_proxy`, `target_rv_fwd`.

**Pipeline script** — `src/pipeline.py`

**Feature engineering documentation** — `docs/feature_engineering.md` 

**GitHub Actions workflow** — `.github/workflows/preprocess.yml` (attatched below)

```yaml
name: Preprocess Pipeline
on:
  schedule:
    - cron: '0 6 * * *'
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - 'src/pipeline.py'
      - 'data/raw/**'
permissions:
  contents: read
jobs:
  preprocess:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.12'
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Collect raw data
        run: python src/collect_yfinance_fred.py
        env:
          FRED_API_KEY: ${{ secrets.FRED_API_KEY }}
      - name: Run preprocessing pipeline
        run: python src/pipeline.py
```
