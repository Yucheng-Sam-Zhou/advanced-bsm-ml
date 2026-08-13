# Data Specification Document
**Project:** Advanced Chooser Option Pricing Model

## Financial Data

- **JPM daily stock prices**
  - Source: Yahoo Finance
  - Columns: Open, High, Low, Close, Volume
  - Frequency: Daily
  - Period: 2018-01-01 to 2024-12-31
  - Use: Underlying asset price for BSM model, volatility calculation, daily returns

- **VIX index**
  - Source: Yahoo Finance
  - Columns: Open, High, Low, Close
  - Frequency: Daily
  - Period: 2018-01-01 to 2024-12-31
  - Use: Market volatility expectation feature for ML models

## Macroeconomic Data

- **10-Year Treasury Rate (DGS10)**
  - Source: FRED
  - Frequency: Daily
  - Period: 2018-01-01 to 2024-12-31
  - Use: Risk-free rate input for BSM formula, matches 1-year option expiration

- **3-Month Treasury Rate (DGS3MO)**
  - Source: FRED
  - Frequency: Daily
  - Period: 2018-01-01 to 2024-12-31
  - Use: Short-term risk-free rate alternative for BSM sensitivity testing

## Sentiment Data

- **JPM news sentiment scores**
  - Source: Alpha Vantage NEWS_SENTIMENT endpoint
  - Range: -1 to 1 (normalized to 0-1 for ML input)
  - Frequency: Daily
  - Period: 2018-01-01 to 2024-12-31
  - Use: Captures market mood as ML feature, addresses BSM's inability to account for sentiment

## Storage
- Format: CSV
- Location: `data/raw/`
- Files: `JPM.csv`, `VIX.csv`, `treasury_10y.csv`, `treasury_3m.csv`