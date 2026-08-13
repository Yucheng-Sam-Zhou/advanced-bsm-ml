"""
BSM Chooser Option Pricing Model
Reference: Rubinstein (1991), Huang et al. (2021)
"""

import numpy as np
from scipy.stats import norm


def simulate_gbm(s0, r, q, sigma, dt, n):
    """
    Simulate terminal stock prices under risk-neutral GBM.
    S_T = S_0 * exp((r - q - sigma^2/2)*dt + sigma*sqrt(dt)*Z)

    Args:
        s0:    Initial stock price
        r:     Risk-free rate (annual)
        q:     Dividend yield (annual)
        sigma: Volatility (annual)
        dt:    Time interval (years)
        n:     Number of paths

    Returns:
        Array of terminal stock prices, shape (n,)
    """
    z = np.random.standard_normal(n)
    return s0 * np.exp((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)


def chooser_payoff(s_t1, s_t2, k):
    """
    Compute chooser option payoffs using Huang et al. (2021) simplified rule.
    Decision at T1: choose call if S_T1 > K, else put.
    Payoff at T2:   call -> max(S_T2 - K, 0), put -> max(K - S_T2, 0)

    Args:
        s_t1: Stock prices at decision date T1, shape (n,)
        s_t2: Stock prices at maturity T2, shape (n,)
        k:    Strike price

    Returns:
        (is_call, payoffs): bool array of choices, float array of payoffs
    """
    is_call = s_t1 > k
    payoffs = np.where(is_call, np.maximum(s_t2 - k, 0), np.maximum(k - s_t2, 0))
    return is_call, payoffs


def price_mc(s0, k, r, q, sigma, t1, t2, n=10000):
    """
    Price a chooser option via two-period Monte Carlo simulation.

    Period 1: S0 -> S_T1 over [0, T1]
    Period 2: S_T1 -> S_T2 over [T1, T2]
    Price = e^{-rT2} * E[payoff]

    Args:
        s0:    Initial stock price
        k:     Strike price
        r:     Risk-free rate
        q:     Dividend yield
        sigma: Volatility
        t1:    Decision date (years)
        t2:    Maturity date (years)
        n:     Number of Monte Carlo paths

    Returns:
        Dict with keys: price, mean_payoff, std_payoff, discount,
        se, call_ratio, s_t1, s_t2, choices, payoffs
    """
    s_t1 = simulate_gbm(s0, r, q, sigma, t1, n)
    s_t2 = simulate_gbm(s_t1, r, q, sigma, t2 - t1, n)
    choices, payoffs = chooser_payoff(s_t1, s_t2, k)
    discount = np.exp(-r * t2)
    pv_payoffs = discount * payoffs
    price = pv_payoffs.mean()
    se = pv_payoffs.std() / np.sqrt(n)
    return {
        "price": price,
        "mean_payoff": payoffs.mean(),
        "std_payoff": payoffs.std(),
        "discount": discount,
        "se": se,
        "call_ratio": choices.mean(),
        "s_t1": s_t1,
        "s_t2": s_t2,
        "choices": choices,
        "payoffs": payoffs,
    }


def bsm_call(s, k, r, q, sigma, t):
    """
    BSM European call price with continuous dividend yield.
    C = S*e^{-qT}*N(d1) - K*e^{-rT}*N(d2)

    Args:
        s:     Current stock price
        k:     Strike price
        r:     Risk-free rate
        q:     Dividend yield
        sigma: Volatility
        t:     Time to expiry (years)

    Returns:
        Call option price
    """
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    return s * np.exp(-q * t) * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)


def bsm_put(s, k, r, q, sigma, t):
    """
    BSM European put price with continuous dividend yield.
    P = K*e^{-rT}*N(-d2) - S*e^{-qT}*N(-d1)

    Args:
        s:     Current stock price
        k:     Strike price
        r:     Risk-free rate
        q:     Dividend yield
        sigma: Volatility
        t:     Time to expiry (years)

    Returns:
        Put option price
    """
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    return k * np.exp(-r * t) * norm.cdf(-d2) - s * np.exp(-q * t) * norm.cdf(-d1)


def rubinstein_chooser(s, k, r, q, sigma, t1, t2):
    """
    Rubinstein (1991) closed-form simple chooser option price.

    V = S*e^{-qT2}*N(d1) - K*e^{-rT2}*N(d2)
        - S*e^{-qT2}*N(-y1) + K*e^{-rT2}*N(-y2)

    where d1, d2 use T2 and y1, y2 use mixed T1/T2 horizon,
    capturing the decision at T1 with payoff at T2.

    Args:
        s:     Current stock price
        k:     Strike price
        r:     Risk-free rate
        q:     Dividend yield
        sigma: Volatility
        t1:    Decision date (years)
        t2:    Maturity date (years)

    Returns:
        Chooser option price
    """
    # T2-horizon terms (call component)
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma**2) * t2) / (sigma * np.sqrt(t2))
    d2 = d1 - sigma * np.sqrt(t2)

    # Mixed T1/T2 terms (put component at decision date)
    y1 = (np.log(s / k) + (r - q) * t2 + 0.5 * sigma**2 * t1) / (sigma * np.sqrt(t1))
    y2 = y1 - sigma * np.sqrt(t1)

    return (s * np.exp(-q * t2) * norm.cdf(d1)
            - k * np.exp(-r * t2) * norm.cdf(d2)
            - s * np.exp(-q * t2) * norm.cdf(-y1)
            + k * np.exp(-r * t2) * norm.cdf(-y2))


def compute_error_metrics(y_true, y_pred):
    """
    Compute standard regression error metrics for model validation.

    Args:
        y_true: Ground-truth values
        y_pred: Predicted values

    Returns:
        Dict with keys: mae, rmse, r2
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    composite = r2 / (1 + rmse / mae) if mae > 0 else np.nan
    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2), "composite": float(composite)}

def chooser_realized_payoff_pv(s_t1_realized, s_t2_realized, k, r, t2,
                                use_proper_rule=False, q=0.0, tau=0.0):
    """
    Compute realized chooser option present value from observed stock path.
    Uses actual future JPM prices — independent of BSM formula.
    Serves as market-proxy target when real transaction prices are unavailable.

    Args:
        s_t1_realized: Actual JPM price at decision date T1
        s_t2_realized: Actual JPM price at maturity T2
        k:             Strike price
        r:             Risk-free rate
        t2:            Total maturity from valuation date (years)
        use_proper_rule: Use Rubinstein's correct decision rule
        q:             Dividend yield (proper rule only)
        tau:           T2 - T1 in years (proper rule only)

    Returns:
        Discounted realized payoff at valuation date
    """
    threshold = k * np.exp(-(r - q) * tau) if use_proper_rule else k
    is_call = s_t1_realized > threshold
    payoff = max(s_t2_realized - k, 0.0) if is_call else max(k - s_t2_realized, 0.0)
    return float(np.exp(-r * t2) * payoff)