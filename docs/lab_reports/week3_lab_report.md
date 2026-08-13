# Week 3 Lab Report
## BSM Chooser Option Pricing Model
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

---

## Objective

The objective of Week 3 was to implement and validate a BSM-based chooser option pricing model following Huang, Wang & Wan (2021). This involved replicating the paper's two-period GBM simulation, implementing the Rubinstein (1991) closed-form analytic formula for cross-validation, and conducting sensitivity and convergence analyses.

---

## Week 2 Visualizations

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

## Methodology & Steps

1. Parameters were loaded from `config/model_params.yaml` matching Huang et al. (2021) Table 2.
2. A two-period GBM simulation was implemented — Period 1 simulates S_T1 from S0, Period 2 simulates S_T2 from S_T1.
3. Chooser decision rule applied at T1: S_T1 > K → call, else → put (Huang's simplified rule).
4. Payoffs computed at T2: call → max(S_T2 - K, 0), put → max(K - S_T2, 0).
5. Monte Carlo price = e^{-rT2} × mean(payoffs) over 10,000 paths.
6. Rubinstein (1991) closed-form formula implemented for analytic cross-validation.
7. Sensitivity analysis conducted across σ, K, r, and q.
8. Price convergence tested from 100 to 100,000 paths.

**Parameter configuration (`config/model_params.yaml`):**

```yaml
model:
  s0: 156.7
  k: 150.0
  r: 0.0015
  sigma: 0.282
  q: 0.0233
  t1: 0.5
  t2: 1.0

simulation:
  n_paths: 10000
```

---

## Challenges & Resolutions

**Paper's Table 3 ambiguity**
Huang et al. (2021) states that S_T1 values were "captured from Yahoo Finance" — implying real historical prices for Period 1. However the reported values are too dispersed to represent consecutive trading days and no specific dates are given. A pure two-period Monte Carlo approach was adopted for both periods, consistent with standard practice and the reference implementation.

---

## Results

### Table 3 Replication — 10 Sample Paths

| Path | S_T1 ($) | Choice | S_T2 ($) | Payoff ($) |
|---|---|---|---|---|
| 1 | 216.01 | CALL | 215.56 | 65.56 |
| 2 | 164.57 | CALL | 213.27 | 63.27 |
| 3 | 184.70 | CALL | 208.45 | 58.45 |
| 4 | 237.55 | CALL | 236.01 | 86.01 |
| 5 | 220.51 | CALL | 233.62 | 83.62 |
| 6 | 125.05 | PUT | 129.60 | 20.40 |
| 7 | 183.64 | CALL | 239.88 | 89.88 |
| 8 | 147.43 | PUT | 137.23 | 12.77 |
| 9 | 148.85 | PUT | 153.64 | 0.00 |
| 10 | 164.91 | CALL | 134.87 | 0.00 |

Values differ from the paper's Table 3 due to different random draws. Decision logic and payoff structure are consistent — CALL when S_T1 > $150, zero payoffs when option expires worthless.

### Monte Carlo vs Analytic Comparison

| Method | Price ($) |
|---|---|
| BSM Call (T2) | 18.6890 |
| BSM Put (T2) | 15.3731 |
| Straddle | 34.0621 |
| Rubinstein analytic | 29.1299 |
| Monte Carlo (10,000 paths) | 28.6974 |
| Difference | 0.4325 |
| Relative error | 1.48% |
| Call ratio | 51.80% |
| Put ratio | 48.20% |

Three key properties confirmed:
- Chooser ($29.13) < Straddle ($34.06) — holder must commit at T1, not T2
- Chooser ($29.13) > Call ($18.69) — flexibility worth $10.44 over a plain call
- Chooser ($29.13) > Put ($15.37) — flexibility worth $13.76 over a plain put

### Price Convergence

![Price Convergence](../price_convergence.png)

| Paths | MC Price ($) | Std Error | Rel. Error (%) |
|---|---|---|---|
| 100 | 29.98 | 3.0512 | 2.92 |
| 500 | 30.21 | 1.3122 | 3.71 |
| 1,000 | 28.99 | 0.9825 | 0.46 |
| 2,000 | 28.20 | 0.6552 | 3.19 |
| 5,000 | 29.14 | 0.4278 | 0.02 |
| 10,000 | 29.22 | 0.3048 | 0.31 |
| 50,000 | 29.15 | 0.1377 | 0.08 |
| 100,000 | 29.16 | 0.0971 | 0.12 |

MC converges to the analytic price at approximately 5,000 paths. Standard error drops from $3.05 to $0.10 as paths increase — confirming √N convergence. 10,000 paths is sufficient for reliable pricing.

### Sensitivity Analysis

![Sensitivity Analysis](../sensitivity_analysis.png)

Results are consistent with BSM theory:
- Higher σ increases both call and put prices
- Higher K decreases call price, increases put price
- Higher r increases call price, decreases put price
- Higher q decreases call price, increases put price
- Chooser price lies between the straddle and the more expensive of call/put across all parameter ranges

---

## Challenges & Resolutions

**Paper's Table 3 ambiguity**
Huang et al. (2021) states S_T1 values were "captured from Yahoo Finance" — implying real historical prices for Period 1. However the reported values are too dispersed to represent consecutive trading days and no dates are given. A pure two-period Monte Carlo approach was adopted for both periods, consistent with standard practice.

---

## Limitations

**1. No-arbitrage assumption**
BSM is derived under perfect arbitrage conditions — no transaction costs, continuous trading, and no market impact. All three are violated in practice, particularly for large positions in less liquid options.

**2. Constant volatility**
BSM assumes σ is fixed over the option's life. In reality volatility changes daily — evidenced clearly in the rolling volatility plots above. This is the primary motivation for ML enhancement in weeks 5–6.

**3. Simplified decision rule**
Huang's rule (S_T1 > K) ignores the time value of money. Rubinstein's theoretically correct rule (S_T1 > Ke^{-(r-q)τ}) accounts for this. The difference is small for these parameters since r ≈ q, but may be material in higher rate environments.

**4. Lognormal returns**
BSM assumes normally distributed log returns. The feature distribution plots above show slight fat tails in JPM's return distribution — extreme moves occur more frequently than the model predicts, as evidenced by the COVID crash in March 2020.

---

## Deliverables

- **`src/bsm_chooser.py`** — attached
- **`config/model_params.yaml`** — shown above
- **`notebooks/week3_bsm_chooser.ipynb`** — attached
