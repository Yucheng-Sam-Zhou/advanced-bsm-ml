import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import numpy as np
import pandas as pd
import pickle
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.bsm_chooser import rubinstein_chooser, price_mc
from src.datasets import build_volatility_dataset, build_pricing_dataset
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Chooser Option Pricing Tool", layout="wide")

# ── Load models ───────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    model_dir = Path(__file__).parent.parent / "models"
    for name, fname in [
        ("LSTM (vol)", "best_vol_model_lstm.pkl"),
        ("GBDT (pricing)", "gbdt_pricing_tuned.pkl"),
    ]:
        path = model_dir / fname
        if path.exists():
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
    return models

# ── Load week 6 results ───────────────────────────────────────
@st.cache_data
def load_week6_results():
    path = Path(__file__).parent.parent / "results" / "week6_results.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

# ── Load data and scalers ─────────────────────────────────────
@st.cache_resource
def load_data_and_scaler():
    df = pd.read_csv(
        Path(__file__).parent.parent / "data/processed/features.csv",
        parse_dates=["Date"], index_col="Date"
    )
    X_vol, _, _ = build_volatility_dataset(df)
    X_price, _, _ = build_pricing_dataset(df)
    scaler_vol = StandardScaler().fit(X_vol.values)
    scaler_price = StandardScaler().fit(X_price.values)
    last_row = df.dropna(subset=["vol_12mo"]).iloc[-1]
    return df, scaler_vol, scaler_price, last_row, list(X_vol.columns), list(X_price.columns)

models = load_models()
week6 = load_week6_results()
df_cached, scaler_vol, scaler_price, last_row, vol_features, price_features = load_data_and_scaler()

# ── Extract metrics from week6_results.json ───────────────────
if week6:
    bsm_mae   = week6["bsm_baseline"]["mae"]
    bsm_rmse  = week6["bsm_baseline"]["rmse"]
    bsm_r2    = week6["bsm_baseline"]["r2"]
    rf_test   = week6["approach1"]["rf_tuned"]
    xgb_test  = week6["approach1"]["xgb_tuned"]
    lstm_test = week6["approach1"]["lstm_tuned"]
    lr_test   = week6["approach2"]["lr"]
    gbdt_test = week6["approach2"]["gbdt_tuned"]
    mlp_test  = week6["approach2"]["mlp_tuned"]
else:
    bsm_mae, bsm_rmse, bsm_r2 = 32.95, 35.46, -0.302
    rf_test   = {"mae": 0.119, "rmse": 0.139, "r2": -1.435}
    xgb_test  = {"mae": 0.135, "rmse": 0.154, "r2": -1.980}
    lstm_test = {"mae": 0.071, "rmse": 0.096, "r2": -0.213}
    lr_test   = {"mae": 61.42, "rmse": 67.04, "r2": -3.654}
    gbdt_test = {"mae": 37.84, "rmse": 39.41, "r2": -0.609}
    mlp_test  = {"mae": 50.94, "rmse": 52.25, "r2": -1.826}

# ── Live data ─────────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_live_data():
    import yfinance as yf
    try:
        jpm_price = yf.Ticker("JPM").fast_info.last_price
        vix_price = yf.Ticker("^VIX").fast_info.last_price
        if jpm_price and vix_price:
            return {"jpm_price": round(jpm_price, 2), "vix": round(vix_price, 2)}
        return None
    except Exception:
        return None

live = fetch_live_data()

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.header("Parameters")
S0    = st.sidebar.number_input("Stock Price (S₀)", value=live["jpm_price"] if live else 156.7, step=1.0)
K     = st.sidebar.number_input("Strike Price (K)", value=150.0, step=1.0)
r     = st.sidebar.number_input("Risk-free Rate (r)", value=0.0015, step=0.001, format="%.4f")
q     = st.sidebar.number_input("Dividend Yield (q)", value=0.0233, step=0.001, format="%.4f")
sigma = st.sidebar.number_input("Volatility (σ)", value=0.282, step=0.01, format="%.4f")
T1    = st.sidebar.number_input("Choice Date T1 (years)", value=0.5, step=0.1)
T2    = st.sidebar.number_input("Maturity T2 (years)", value=1.0, step=0.1)

st.sidebar.header("Live Data")
if live:
    st.sidebar.metric("Live JPM", f"${live['jpm_price']}")
    st.sidebar.metric("Live VIX", f"{live['vix']}")
else:
    st.sidebar.caption("Live data unavailable — using manual inputs")

sent_col = "sentiment_score" if "sentiment_score" in last_row.index else "sentiment_proxy"
with st.sidebar.expander("Advanced ML Features", expanded=False):
    vol_1mo   = st.number_input("vol_1mo",  value=float(last_row["vol_1mo"]),  format="%.4f")
    vol_3mo   = st.number_input("vol_3mo",  value=float(last_row["vol_3mo"]),  format="%.4f")
    vol_12mo  = st.number_input("vol_12mo", value=float(last_row["vol_12mo"]), format="%.4f")
    vix_input = st.number_input("VIX",      value=float(last_row["vix_close"]), format="%.2f")
    sentiment = st.number_input("Sentiment", value=float(last_row[sent_col]),  format="%.4f")

# ── Main ──────────────────────────────────────────────────────
st.title("Chooser Option Pricing Tool")

# ── BSM Pricing ───────────────────────────────────────────────
st.header("BSM Pricing")
d1 = (np.log(S0/K) + (r - q + 0.5*sigma**2)*T2) / (sigma*np.sqrt(T2))
d2 = d1 - sigma*np.sqrt(T2)
bsm_call = S0*np.exp(-q*T2)*norm.cdf(d1) - K*np.exp(-r*T2)*norm.cdf(d2)
bsm_put  = K*np.exp(-r*T2)*norm.cdf(-d2) - S0*np.exp(-q*T2)*norm.cdf(-d1)
chooser  = rubinstein_chooser(S0, K, r, q, sigma, T1, T2)
straddle = bsm_call + bsm_put

col1, col2, col3, col4 = st.columns(4)
col1.metric("BSM Call", f"${bsm_call:.2f}")
col2.metric("BSM Put", f"${bsm_put:.2f}")
col3.metric("Chooser (Rubinstein)", f"${chooser:.2f}")
col4.metric("Straddle", f"${straddle:.2f}")

# MC error margin
mc = price_mc(S0, K, r, q, sigma, T1, T2, n=1000)
se = mc["se"]
st.caption(
    f"BSM Chooser 95% CI: [\\${chooser - 1.96*se:.2f}, \\${chooser + 1.96*se:.2f}] "
    f"— Monte Carlo SE: \\${se:.4f} (1,000 paths)"
)

# ── Sensitivity Analysis ──────────────────────────────────────
st.header("Sensitivity Analysis")
tab1, tab2, tab3 = st.tabs(["Volatility Stress", "Rate Shock", "Price Trends"])

with tab1:
    sigmas = np.linspace(sigma * 0.5, sigma * 1.5, 50)
    prices = [rubinstein_chooser(S0, K, r, q, s, T1, T2) for s in sigmas]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sigmas, prices, color="steelblue", linewidth=2)
    ax.axvline(sigma, color="red", linestyle="--", alpha=0.7, label=f"Base σ={sigma:.3f}")
    ax.set_xlabel("Volatility (σ)")
    ax.set_ylabel("Chooser Price ($)")
    ax.set_title("Chooser Price vs Volatility")
    ax.legend()
    st.pyplot(fig)

with tab2:
    rates = np.linspace(max(r - 0.03, 0.0001), r + 0.03, 50)
    rate_prices = [rubinstein_chooser(S0, K, rr, q, sigma, T1, T2) for rr in rates]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rates, rate_prices, color="darkorange", linewidth=2)
    ax.axvline(r, color="red", linestyle="--", alpha=0.7, label=f"Base r={r:.4f}")
    ax.set_xlabel("Risk-free Rate (r)")
    ax.set_ylabel("Chooser Price ($)")
    ax.set_title("Chooser Price vs Interest Rate")
    ax.legend()
    st.pyplot(fig)

with tab3:
    hist = df_cached.dropna(subset=["vol_12mo", "treasury_10y", "dividend_yield"])
    bsm_series = hist.apply(
        lambda row: rubinstein_chooser(
            row["jpm_close"], K, row["treasury_10y"],
            row["dividend_yield"] if not np.isnan(row["dividend_yield"]) else 0.0,
            row["vol_12mo"], T1, T2
        ), axis=1
    )
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()
    ax1.plot(hist.index, hist["jpm_close"], color="steelblue", linewidth=1, label="JPM Close")
    ax2.plot(hist.index, bsm_series, color="darkorange", linewidth=1, label="BSM Chooser")
    ax1.set_ylabel("JPM Price ($)", color="steelblue", fontsize=9)
    ax2.set_ylabel("Chooser Price ($)", color="darkorange", fontsize=9)
    ax1.set_title("JPM Price and BSM Chooser Price (2018–2024)", fontsize=11)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    st.pyplot(fig)

# ── Model Performance Benchmark ───────────────────────────────
st.header("Model Performance Benchmark")
benchmark = pd.DataFrame([
    {"Model": "BSM Baseline",  "Type": "—",       "MAE ($)": round(bsm_mae, 2),          "RMSE ($)": round(bsm_rmse, 2),          "R²": round(bsm_r2, 3)},
    {"Model": "RF (tuned)",    "Type": "Vol→BSM", "MAE ($)": round(rf_test["mae"], 3),    "RMSE ($)": round(rf_test["rmse"], 3),   "R²": round(rf_test["r2"], 3)},
    {"Model": "XGB (tuned)",   "Type": "Vol→BSM", "MAE ($)": round(xgb_test["mae"], 3),   "RMSE ($)": round(xgb_test["rmse"], 3),  "R²": round(xgb_test["r2"], 3)},
    {"Model": "LSTM (tuned)",  "Type": "Vol→BSM", "MAE ($)": round(lstm_test["mae"], 3),  "RMSE ($)": round(lstm_test["rmse"], 3), "R²": round(lstm_test["r2"], 3)},
    {"Model": "LR",            "Type": "Direct",  "MAE ($)": round(lr_test["mae"], 2),    "RMSE ($)": round(lr_test["rmse"], 2),   "R²": round(lr_test["r2"], 3)},
    {"Model": "GBDT (tuned)",  "Type": "Direct",  "MAE ($)": round(gbdt_test["mae"], 2),  "RMSE ($)": round(gbdt_test["rmse"], 2), "R²": round(gbdt_test["r2"], 3)},
    {"Model": "MLP (tuned)",   "Type": "Direct",  "MAE ($)": round(mlp_test["mae"], 2),   "RMSE ($)": round(mlp_test["rmse"], 2),  "R²": round(mlp_test["r2"], 3)},
])
st.dataframe(benchmark, width='stretch')

# Performance metrics bar chart
fig, ax = plt.subplots(figsize=(10, 4))
a2_models = benchmark[benchmark["Type"] == "Direct"]
colors = ["gray"] + ["steelblue"] * len(a2_models)
plot_df = pd.concat([benchmark[benchmark["Model"] == "BSM Baseline"], a2_models])
ax.barh(plot_df["Model"][::-1], plot_df["MAE ($)"][::-1], color=colors[::-1], alpha=0.8)
ax.axvline(bsm_mae, color="red", linestyle="--", alpha=0.7, label="BSM Baseline MAE")
ax.set_xlabel("MAE ($)", fontsize=9)
ax.set_title("ML Model MAE vs BSM Baseline", fontsize=11)
ax.legend(fontsize=8)
st.pyplot(fig)

# ── ML Model Predictions ──────────────────────────────────────
st.header("ML Model Predictions")

overrides = {
    "vol_1mo": vol_1mo,
    "vol_3mo": vol_3mo,
    "vol_12mo": vol_12mo,
    "vix_close": vix_input,
    sent_col: sentiment,
}

def build_feature_vector(last_row, features, overrides):
    vec = []
    for f in features:
        if f in overrides:
            vec.append(overrides[f])
        elif f == "jpm_close":
            vec.append(S0)
        elif f == "treasury_10y":
            vec.append(r)
        elif f == "dividend_yield":
            vec.append(q)
        elif f == "moneyness":
            vec.append(S0 / K)
        else:
            vec.append(float(last_row[f]) if not pd.isna(last_row[f]) else 0.0)
    return np.array(vec).reshape(1, -1)

# LSTM — Approach 1
try:
    import torch
    vol_vec = build_feature_vector(last_row, vol_features, overrides)
    vol_vec_s = scaler_vol.transform(vol_vec)
    seq_len = 21
    X_seq = torch.tensor(
        np.repeat(vol_vec_s, seq_len, axis=0)[np.newaxis, :, :],
        dtype=torch.float32
    )
    models["LSTM (vol)"].eval()
    with torch.no_grad():
        sigma_pred = float(models["LSTM (vol)"](X_seq).numpy()[0])
    chooser_lstm = rubinstein_chooser(S0, K, r, q, sigma_pred, T1, T2)
    st.subheader("LSTM Volatility Prediction")
    col1, col2 = st.columns(2)
    col1.metric("Predicted σ", f"{sigma_pred:.4f}")
    col2.metric("Chooser Price (LSTM σ)", f"${chooser_lstm:.2f}")
except Exception as e:
    st.warning(f"LSTM prediction unavailable: {e}")

# GBDT — Approach 2
try:
    price_vec = build_feature_vector(last_row, price_features, overrides)
    price_vec_s = scaler_price.transform(price_vec)
    gbdt_pred = float(models["GBDT (pricing)"].predict(price_vec_s)[0])
    gbdt_margin = 1.96 * gbdt_test["rmse"]
    st.subheader("GBDT Direct Pricing")
    st.metric("GBDT Chooser Price", f"${gbdt_pred:.2f}")
    st.caption(f"Approximate 95% margin: ±\\${gbdt_margin:.2f} (1.96 × test RMSE)")
except Exception as e:
    st.warning(f"GBDT prediction unavailable: {e}")