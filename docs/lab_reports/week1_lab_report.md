# Week 1 Lab Report
## Data Source Design & Initial Collection
**Project:** Advanced Chooser Option Pricing Model   
**Date:** June 2026

---

## Objective

The objective of Week 1 was to design the data pipeline and collect the initial raw dataset required for the Advanced Chooser Option Pricing Model. This involved defining data requirements, configuring API connections, and collecting financial and macroeconomic data for JPMorgan Chase (JPM) over the period 2018–2024.

---

## Methodology & Steps

Data collection followed a structured sequence:

1. Set up Python virtual environment on macOS with all required libraries.
2. Defined data requirements across three categories: financial, macroeconomic, and sentiment.
3. Configured API connections for Yahoo Finance (`yfinance`) and FRED (`fredapi`).
4. Identified Yahoo Finance rate limit issue on local network; re-routed data collection through Google Colab.
5. Collected JPM stock prices and VIX index (2018–2024) via Colab; transferred CSV files manually to `data/raw/`.
6. Collected 10-Year and 3-Month US Treasury rates directly from FRED on local machine.
7. Packaged all collection logic into standalone script `collect_yfinance_fred.py`.
8. Created `requirements.txt` for cross-platform environment reproducibility.

API keys for FRED and Alpha Vantage are stored in a `.env` file and loaded at runtime using `python-dotenv`. This approach avoids hardcoding sensitive credentials in source code and prevents accidental exposure when sharing or version-controlling the project.

---

## Challenges & Resolutions

The primary challenge encountered was the failure to consistently fetch data from Yahoo Finance on the local network. The error returned was:

```
YFRateLimitError: Too Many Requests. Rate limited. Try after a while.
```

According to the [yfinance official documentation](https://ranaroussi.github.io/yfinance/), yfinance uses Yahoo's publicly available APIs intended for personal use only. This happens because yfinance scrapes Yahoo Finance web endpoints and HTML pages — Yahoo detects rapid requests from the same IP and rate-limits or temporarily bans them.

Several solutions were considered:

- **Wait and retry** — the block is temporary and lifts after a period of inactivity.
- **Retry logic with delays** — implementing `time.sleep()` between requests to reduce frequency.
- **Alternative data source** — switching to a paid API such as Alpha Vantage or Bloomberg.
- **Google Colab** — running collection on Google's cloud infrastructure, which uses a different IP not subject to the local network block.

For this week, data was successfully collected via Google Colab and transferred manually to `data/raw/`. The possibility of implementing a more robust retry mechanism or switching to an alternative API will be explored in Week 2 if the issue persists.

---

## Deliverables

### Data Specification Document

Data requirements were defined across three categories:

- **Financial data:** JPM daily OHLCV prices and VIX index. These are the direct inputs to the BSM pricing model and ML feature set.
- **Macroeconomic data:** 10-Year and 3-Month US Treasury rates from FRED, used as the risk-free rate input in the BSM formula.
- **Sentiment data:** Daily sentiment scores derived from news and analyst coverage of JPM. Potential sources include news sentiment APIs, analyst tone indicators, and social media signals. Collection is deferred to Week 2.

| Data | Source | Frequency | Period | Purpose |
|---|---|---|---|---|
| JPM OHLCV | Yahoo Finance | Daily | 2018–2024 | Underlying asset price |
| VIX index | Yahoo Finance | Daily | 2018–2024 | Volatility feature |
| 10Y Treasury | FRED | Daily | 2018–2024 | Risk-free rate (BSM) |
| 3M Treasury | FRED | Daily | 2018–2024 | Alternative risk-free rate |
| Sentiment score | TBD | Daily | 2018–2024 | ML sentiment feature |

### API Connection Script

The following is the content of `scripts/data_collection/collect_yfinance_fred.py`:

```python
import yfinance as yf
import pandas as pd
from fredapi import Fred
from dotenv import load_dotenv
import os

load_dotenv()
fred_key = os.getenv("FRED_API_KEY")

BASE_DIR = "../data/raw"
START_DATE = "2018-01-01"
END_DATE = "2024-12-31"

os.makedirs(BASE_DIR, exist_ok=True)

jpm = yf.download("JPM", start=START_DATE, end=END_DATE, auto_adjust=True)
jpm.to_csv(f"{BASE_DIR}/JPM.csv")
print(f"JPM saved: {len(jpm)} rows")

vix = yf.download("^VIX", start=START_DATE, end=END_DATE, auto_adjust=True)
vix.to_csv(f"{BASE_DIR}/VIX.csv")
print(f"VIX saved: {len(vix)} rows")

fred = Fred(api_key=fred_key)
treasury_10y = fred.get_series("DGS10", start=START_DATE, end=END_DATE)
treasury_3m = fred.get_series("DGS3MO", start=START_DATE, end=END_DATE)
treasury_10y.to_csv(f"{BASE_DIR}/treasury_10y.csv")
treasury_3m.to_csv(f"{BASE_DIR}/treasury_3m.csv")
print(f"Treasury 10Y saved: {len(treasury_10y)} rows")
print(f"Treasury 3M saved: {len(treasury_3m)} rows")

print("All data collected successfully")
```

### Raw Dataset

| File | Source | Rows | Frequency | Period |
|---|---|---|---|---|
| JPM.csv | Yahoo Finance | 1,760 | Daily | 2018–2024 |
| VIX.csv | Yahoo Finance | 1,760 | Daily | 2018–2024 |
| treasury_10y.csv | FRED | 1,822 | Daily | 2018–2024 |
| treasury_3m.csv | FRED | 1,822 | Daily | 2018–2024 |
