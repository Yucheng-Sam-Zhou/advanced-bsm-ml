"""
Dataset builders and time-series splits for ML models.
Defines feature sets, generates targets, and splits data chronologically.
"""

import numpy as np
import pandas as pd
from src.bsm_chooser import rubinstein_chooser, chooser_realized_payoff_pv

# Fixed model parameters
K = 150.0
T1 = 0.5
T2 = 1.0

# Base features — sentiment column resolved dynamically
BASE_FEATURES = [
    "jpm_close", "jpm_high", "jpm_low", "jpm_volume",
    "vix_close", "treasury_10y", "treasury_3m",
    "log_return", "vol_1mo", "vol_3mo", "vol_12mo",
    "volume_ma_1mo", "high_low_range_pct", "dividend_yield",
    "vix_jpm_corr_3mo", "treasury_momentum_1mo",
    "trading_day", "moneyness"
]

# Keep for backward compatibility
FEATURES_VOL = BASE_FEATURES + ["sentiment_proxy"]
FEATURES_PRICING = BASE_FEATURES + ["sentiment_proxy"]


def get_sentiment_col(df):
    """
    Returns real sentiment column if available, else proxy.
    """
    if "sentiment_score" in df.columns and df["sentiment_score"].notna().sum() > 100:
        return "sentiment_score"
    return "sentiment_proxy"


def get_features(df):
    """
    Returns full feature list with correct sentiment column.
    """
    return BASE_FEATURES + [get_sentiment_col(df)]


def build_volatility_dataset(df):
    """
    Build feature matrix and target for Approach 1 — volatility forecasting.
    Target: target_rv_fwd (forward realized volatility)
    Drops rows with NaN in target, key features, or any feature column.

    Args:
        df: Processed features DataFrame from features.csv

    Returns:
        X: Feature DataFrame
        y: Target array (forward realized vol)
        dates: DatetimeIndex
    """
    data = df.dropna(subset=["target_rv_fwd", "vol_12mo", "log_return"]).copy()
    features = get_features(data)
    data = data.dropna(subset=features).copy()
    X = data[features]
    y = data["target_rv_fwd"].values
    dates = data.index
    return X, y, dates


def build_pricing_dataset(df):
    """
    Build feature matrix and target for Approach 2 — end-to-end pricing.
    Target: chooser_realized_payoff_pv using real future JPM prices.
    """
    T1_DAYS = 21
    T2_DAYS = 252

    data = df.dropna(subset=["vol_12mo", "log_return", "dividend_yield"]).copy()
    rows = []

    for i in range(len(data) - T2_DAYS):
        row = data.iloc[i]
        s_t1 = data.iloc[i + T1_DAYS]["jpm_close"]
        s_t2 = data.iloc[i + T2_DAYS]["jpm_close"]
        r = row["treasury_10y"]
        q = row["dividend_yield"] if not np.isnan(row["dividend_yield"]) else 0.0

        proxy = chooser_realized_payoff_pv(
            s_t1_realized=s_t1,
            s_t2_realized=s_t2,
            k=K,
            r=r,
            t2=T2,
            use_proper_rule=False,
        )
        rows.append(proxy)

    data = data.iloc[:len(rows)].copy()
    data["chooser_realized_payoff_pv"] = rows

    features = get_features(data)
    # Drop any remaining NaN feature rows from warm-up periods
    data = data.dropna(subset=features).copy()

    X = data[features]
    y = data["chooser_realized_payoff_pv"].values
    dates = data.index
    return X, y, dates


def time_series_split(X, y, dates, train_frac=0.70, val_frac=0.15):
    """
    Split data into train/val/test sets chronologically.
    No shuffling — preserves time order to prevent look-ahead bias.
    """
    n = len(dates)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    X_arr = X.values if isinstance(X, pd.DataFrame) else X

    X_train, y_train = X_arr[:n_train], y[:n_train]
    X_val, y_val = X_arr[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X_arr[n_train + n_val:], y[n_train + n_val:]

    dates_train = dates[:n_train]
    dates_val = dates[n_train:n_train + n_val]
    dates_test = dates[n_train + n_val:]

    return (
        (X_train, y_train, dates_train),
        (X_val, y_val, dates_val),
        (X_test, y_test, dates_test),
    )