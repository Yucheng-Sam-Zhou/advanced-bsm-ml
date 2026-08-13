# Feature Engineering Documentation
**Project:** Advanced Chooser Option Pricing Model  
**Week:** 2 | **Dataset:** `data/processed/features.csv`

---

## 1. Feature Summary Table

| Column | Category | Description | Window |
|---|---|---|---|
| `treasury_10y` | Raw | 10-year US Treasury rate (decimal) | — |
| `treasury_3m` | Raw | 3-month US Treasury rate (decimal) | — |
| `jpm_open` | Raw | JPM daily open price | — |
| `jpm_high` | Raw | JPM daily high price | — |
| `jpm_low` | Raw | JPM daily low price | — |
| `jpm_close` | Raw | JPM daily close price | — |
| `jpm_volume` | Raw | JPM daily trading volume | — |
| `vix_close` | Raw | VIX index close | — |
| `jpm_dividends` | Raw | JPM dividend payment (0 on non-dividend days) | — |
| `trading_day` | Flag | 1 = real trading day, 0 = weekend/holiday | — |
| `jpm_close_outlier` | Flag | IQR outlier flag for JPM close | — |
| `jpm_open_outlier` | Flag | IQR outlier flag for JPM open | — |
| `jpm_high_outlier` | Flag | IQR outlier flag for JPM high | — |
| `jpm_low_outlier` | Flag | IQR outlier flag for JPM low | — |
| `jpm_volume_outlier` | Flag | IQR outlier flag for JPM volume | — |
| `vix_close_outlier` | Flag | IQR outlier flag for VIX close | — |
| `treasury_10y_outlier` | Flag | IQR outlier flag for 10Y Treasury | — |
| `treasury_3m_outlier` | Flag | IQR outlier flag for 3M Treasury | — |
| `log_return` | Traditional | Daily log return of JPM close | 1 day |
| `vol_1mo` | Traditional | Annualized realized volatility | 21 trading days |
| `vol_3mo` | Traditional | Annualized realized volatility | 63 trading days |
| `vol_12mo` | Traditional | Annualized realized volatility | 252 trading days |
| `volume_ma_1mo` | Traditional | Rolling mean of daily volume | 21 trading days |
| `high_low_range_pct` | Traditional | Intraday range as % of close | 1 day |
| `dividend_yield` | Traditional | Annualized dividend yield | Last 4 payments |
| `vix_jpm_corr_3mo` | Advanced | Rolling JPM-VIX return correlation | 63 trading days |
| `treasury_momentum_1mo` | Advanced | 30-day change in 10Y Treasury rate | 30 calendar days |
| `sentiment_proxy` | Advanced | 1 - normalized VIX | 365 calendar days |
| `target_rv_fwd` | **Target** | **Forward realized volatility** | **21 trading days** |

---

## 2. Features

**`log_return`** — `log(close_t / close_{t-1})`

**`vol_1mo`, `vol_3mo`, `vol_12mo`** — rolling standard deviation of `log_return` annualized by √252 over 21, 63, and 252 trading days respectively

**`volume_ma_1mo`** — rolling mean of JPM daily volume over 21 trading days

**`high_low_range_pct`** — `(High - Low) / Close × 100`

**`dividend_yield`** — sum of last 4 non-zero dividend payments divided by current close price, forward-filled

**`vix_jpm_corr_3mo`** — rolling Pearson correlation between JPM log returns and VIX percentage changes over 63 trading days

**`treasury_momentum_1mo`** — `treasury_10y_t - treasury_10y_{t-30}`

**`sentiment_proxy`** — `1 - (VIX - VIX_min) / (VIX_max - VIX_min)` over a 365-day rolling calendar window

---

## 3. Target Variable

**`target_rv_fwd`** — forward-looking realized volatility over the next 21 trading days, annualized by √252. Computed using `shift(-21)` to ensure the window starts strictly after the current date. Used exclusively as the ML prediction label in weeks 5–6 and must never be used as a model input feature.

*This target variable was developed in collaboration with AI.*
