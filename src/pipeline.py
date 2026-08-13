"""
Pipeline of Advanced Chooser Option Pricing Model
Loads raw data, cleans, engineers features, saves processed dataset.
"""

import numpy as np
import pandas as pd
import os
from pathlib import Path

# ── Parameters ────────────────────────────────────────────────
START_DATE = "2018-01-01"
END_DATE = "2024-12-31"
TRADING_DAYS = 252          # annualization factor (BSM convention)
TARGET_HORIZON = 21         # forward realized-vol window (~1 month)
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
K = 150.0                    # Strike price 

# ── Step 1: Load Raw Data ─────────────────────────────────────
def load_data():
    print("[1/6] Loading raw data...")

    jpm = pd.read_csv(f"{RAW_DIR}/JPM.csv", header=[0, 1], index_col=0, parse_dates=True)
    jpm.index.name = "Date"
    jpm.columns = jpm.columns.get_level_values(0)
    jpm = jpm[jpm.index != "Date"]
    jpm.index = pd.to_datetime(jpm.index, utc=True).normalize().tz_localize(None)
    jpm = jpm.drop(columns=["Stock Splits"], errors="ignore")
    jpm["Dividends"] = jpm["Dividends"].fillna(0)
    # coerce to numeric defensively rather than blind astype(float)
    jpm = jpm.apply(pd.to_numeric, errors="coerce")

    vix = pd.read_csv(f"{RAW_DIR}/VIX.csv", header=[0, 1], index_col=0, parse_dates=True)
    vix.index.name = "Date"
    vix.columns = vix.columns.get_level_values(0)
    vix = vix[vix.index != "Date"]
    vix.index = pd.to_datetime(vix.index, utc=True).normalize().tz_localize(None)
    vix = vix.apply(pd.to_numeric, errors="coerce")

    treasury_10y = pd.read_csv(f"{RAW_DIR}/treasury_10y.csv",
                               parse_dates=["Unnamed: 0"], index_col="Unnamed: 0")
    treasury_10y.index.name = "Date"
    treasury_10y.columns = ["rate"]
    treasury_10y.index = pd.to_datetime(treasury_10y.index).normalize()

    treasury_3m = pd.read_csv(f"{RAW_DIR}/treasury_3m.csv",
                              parse_dates=["Unnamed: 0"], index_col="Unnamed: 0")
    treasury_3m.index.name = "Date"
    treasury_3m.columns = ["rate"]
    treasury_3m.index = pd.to_datetime(treasury_3m.index).normalize()

    print(f"  JPM: {jpm.shape} | VIX: {vix.shape} | "
          f"Treasury 10Y: {treasury_10y.shape} | Treasury 3M: {treasury_3m.shape}")

    return jpm, vix, treasury_10y, treasury_3m


# ── Step 2: Merge ─────────────────────────────────────────────
def merge(jpm, vix, treasury_10y, treasury_3m):
    print("[2/6] Merging onto full calendar index...")

    full_calendar = pd.date_range(start=START_DATE, end=END_DATE, freq="D")

    df = pd.DataFrame(index=full_calendar)
    df.index.name = "Date"
    df["treasury_10y"] = treasury_10y["rate"].reindex(full_calendar)
    df["treasury_3m"] = treasury_3m["rate"].reindex(full_calendar)
    df["jpm_open"] = jpm["Open"].reindex(full_calendar)
    df["jpm_high"] = jpm["High"].reindex(full_calendar)
    df["jpm_low"] = jpm["Low"].reindex(full_calendar)
    df["jpm_close"] = jpm["Close"].reindex(full_calendar)
    df["jpm_volume"] = jpm["Volume"].reindex(full_calendar)
    df["jpm_dividends"] = jpm["Dividends"].reindex(full_calendar).fillna(0)
    df["vix_close"] = vix["Close"].reindex(full_calendar)

    print(f"  Merged shape: {df.shape}")
    return df


# ── Step 3: Fill (rates only — NO equity-price interpolation) ─────
def fill_rates(df):
    print("[3/6] Filling rates (equity prices left untouched)...")

    # Flag genuine trading days BEFORE any filling
    df["trading_day"] = (~df["jpm_close"].isna()).astype(int)

    # Rates are slow-moving BSM inputs (r); forward-fill across
    # non-trading days is causal and defensible. Convert % -> decimal.
    df["treasury_10y"] = (df["treasury_10y"] / 100.0).ffill()
    df["treasury_3m"] = (df["treasury_3m"] / 100.0).ffill()

    # Equity OHLC / volume are intentionally NOT interpolated.
    # Interpolating prices across weekends fabricates returns and
    # biases volatility downward. Return-derived features are computed
    # on real trading days only (see engineer()).

    print(f"  Trading days: {df['trading_day'].sum()} | "
          f"Non-trading: {(df['trading_day'] == 0).sum()}")
    return df


# ── Step 4: Flag outliers (trading days only) ─────────────────
def flag_outliers(df):
    print("[4/6] Flagging outliers...")

    cols = ["jpm_close", "jpm_open", "jpm_high", "jpm_low",
            "jpm_volume", "vix_close", "treasury_10y", "treasury_3m"]

    for col in cols:
        # IQR computed on observed values only (NaNs ignored by quantile)
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[f"{col}_outlier"] = ((df[col] < lower) | (df[col] > upper)).astype(int)

    print(f"  Outlier flags added: {[c for c in df.columns if c.endswith('_outlier')]}")
    return df



# ── Step 5: Engineer features (causal) + target (forward) ──────
def engineer(df):
    print("[5/6] Engineering features...")
 
    td = df[df["trading_day"] == 1].copy()
    td["log_return"] = np.log(td["jpm_close"] / td["jpm_close"].shift(1))
 
    def roll_vol(w, m):
        return td["log_return"].rolling(w, min_periods=m).std() * np.sqrt(TRADING_DAYS)
 
    td["vol_1mo"] = roll_vol(21, 10)
    td["vol_3mo"] = roll_vol(63, 30)
    td["vol_12mo"] = roll_vol(252, 120)
 
    td["volume_ma_1mo"] = td["jpm_volume"].rolling(21, min_periods=10).mean()
    td["high_low_range_pct"] = (td["jpm_high"] - td["jpm_low"]) / td["jpm_close"] * 100
 
    vix_change = td["vix_close"].pct_change()
    td["vix_jpm_corr_3mo"] = td["log_return"].rolling(63, min_periods=30).corr(vix_change)
 
    # FIX 1: forward realized vol over the NEXT 21 trading days (t+1 .. t+21).
    # Compute trailing rolling std, then shift back by the horizon so each day
    # is labelled with the vol of the following month (no 21-day gap).
    fwd = td["log_return"].rolling(TARGET_HORIZON, min_periods=TARGET_HORIZON).std()
    td["target_rv_fwd"] = fwd.shift(-TARGET_HORIZON) * np.sqrt(TRADING_DAYS)
 
    # ← Merge td features back onto calendar frame
    td_cols = ["log_return", "vol_1mo", "vol_3mo", "vol_12mo",
               "volume_ma_1mo", "high_low_range_pct", "vix_jpm_corr_3mo",
               "target_rv_fwd"]
    df[td_cols] = td[td_cols].reindex(df.index)
 
    # Calendar-based features
    div_events = df.loc[df["jpm_dividends"] > 0, "jpm_dividends"]
    trailing_div = div_events.rolling(4, min_periods=1).sum()
    df["dividend_yield"] = trailing_div.reindex(df.index).ffill() / df["jpm_close"]
 
    df["treasury_momentum_1mo"] = df["treasury_10y"].diff(30)
 
    df["moneyness"] = df["jpm_close"] / K
 
    # Sentiment proxy (keep for backward compatibility)
    vix = df["vix_close"]
    vix_min = vix.rolling(365, min_periods=30).min()
    vix_max = vix.rolling(365, min_periods=30).max()
    spread = (vix_max - vix_min).replace(0, np.nan)
    df["sentiment_proxy"] = 1 - (vix - vix_min) / spread
 
    # Real sentiment score — merge if available
    sentiment_path = Path(RAW_DIR) / "sentiment.csv"
    if sentiment_path.exists():
        sentiment_df = pd.read_csv(sentiment_path, parse_dates=["date"], index_col="date")
        sentiment_df.index.name = "Date"
        # FIX 3: cap forward-fill so a single score does not propagate for weeks
        # when news is sparse. 5 trading days ~= one week of carry-forward.
        df["sentiment_score"] = (
            sentiment_df["sentiment_score"].reindex(df.index).ffill(limit=5)
        )
        print("  Real sentiment scores merged")
    else:
        df["sentiment_score"] = np.nan
        print("  Sentiment data not yet complete — skipping")
 
    return df

# ── Step 6: Save ──────────────────────────────────────────────
def save(df):
    print("[6/6] Saving processed dataset...")

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    out = df[df["trading_day"] == 1].copy()
    out.to_csv(f"{PROCESSED_DIR}/features.csv")
    print(f"  Saved: {out.shape} -> {PROCESSED_DIR}/features.csv")
    print(f"  Date range: {out.index.min().date()} to {out.index.max().date()}")
    return out


# ── Run pipeline ──────────────────────────────────────────────
def run_pipeline():
    print("=" * 50)
    print("PREPROCESSING PIPELINE (BSM vol prediction)")
    print("=" * 50)

    jpm, vix, treasury_10y, treasury_3m = load_data()
    df = merge(jpm, vix, treasury_10y, treasury_3m)
    df = fill_rates(df)
    df = flag_outliers(df)
    df = engineer(df)
    save(df)

    print("=" * 50)
    print("Pipeline completed successfully")
    print("=" * 50)


if __name__ == "__main__":
    run_pipeline()