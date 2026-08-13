# Week 4 Lab Report
## BSM Model Baseline Evaluation
**Project:** Advanced Chooser Option Pricing Model  
**Date:** July 2026

---

## Objective

The objective of Week 4 was to evaluate the BSM chooser option pricing model established in Week 3, compute error metrics, identify failure modes, and establish a performance benchmark for ML model comparison in Weeks 5–6.

---

## Methodology & Steps

1. Loaded processed dataset (`data/processed/features.csv`) containing real S, r, q, σ across 2018–2024.
2. Ran BSM across all 1,759 trading days using three volatility inputs — `vol_1mo`, `vol_3mo`, `vol_12mo`.
3. Used Monte Carlo simulation (10,000 paths) as proxy actual — direct CME chooser transaction prices are not publicly available.
4. Computed MAE, RMSE, R² between MC and Rubinstein analytic prices.
5. Identified failure modes — volatility input sensitivity, VIX regime pricing, sentiment impact gap.
6. Established regime-split benchmark separating high/low VIX and outlier/normal days.
7. Documented baseline performance in `docs/validation_report.md` and `docs/bsm_benchmark.md`.

---

## Challenges & Resolutions

**No CME transaction data**
The project document specifies CME Group historical data as the validation benchmark. Chooser options are OTC instruments — no public CME transaction series exists for this specific instrument. Monte Carlo simulation was adopted as a transparent and reproducible proxy, measuring implementation consistency between MC and analytic methods rather than real-market accuracy. This limitation is explicitly documented in both deliverable reports.

---

## Limitations

**No real market prices**
Error metrics measure MC vs analytic agreement — not BSM accuracy against real transaction prices. MAE ≈ $0.20 reflects MC sampling noise, not genuine pricing error. This distinction must be acknowledged in cross-model comparisons.

**Monte Carlo noise**
MC introduces stochastic noise which obscures the genuine pricing error signal in temporal analysis, particularly visible in the error over time plot where spikes correspond to MC variance increases during volatile regimes rather than pure BSM mispricing.

**Constant volatility**
BSM assumes σ is fixed over the option's life. The volatility sensitivity analysis shows up to $39 price disagreement between `vol_1mo` and `vol_12mo` inputs — confirming this assumption is materially violated in practice.

**Sentiment gap**
BSM is entirely blind to sentiment. The failure mode analysis shows no relationship between sentiment proxy movements and BSM pricing adjustments — a systematic gap that ML models are intended to address.

---

## Results

### Error Metrics

| Vol Input | Rows | MAE ($) | RMSE ($) | R² |
|---|---|---|---|---|
| vol_1mo | 1,749 | 0.2004 | 0.2959 | 0.9998 |
| vol_3mo | 1,729 | 0.2072 | 0.2890 | 0.9998 |
| vol_12mo | 1,639 | 0.2108 | 0.2815 | 0.9997 |

### Regime Analysis

| Regime | Mean Chooser Price ($) | Std ($) |
|---|---|---|
| High VIX (>30) | 67.21 | 23.72 |
| Low VIX (≤30) | 43.49 | 18.67 |
| Outlier days | 82.80 | 12.04 |
| Normal days | 44.11 | 19.14 |

BSM prices chooser options 54% higher during high volatility periods and 88% higher on outlier days.

### Failure Mode Analysis

![Failure Modes](../failure_modes.png)

Three panels showing BSM's core failure modes across 2018–2024:

**Panel 1 — Volatility Input Sensitivity:** Price spread between `vol_1mo` and `vol_12mo` is near zero pre-2020, spikes to +$39 during COVID as short-term vol explodes, then turns persistently negative post-2020 as `vol_1mo` mean-reverts faster than `vol_12mo`. BSM has no principled way to choose between volatility inputs — the $39 spread represents irreducible pricing uncertainty from σ selection alone.

**Panel 2 — Chooser Price vs VIX:** Chooser price and VIX move closely during crisis periods — COVID 2020 and 2022 rate hikes both show simultaneous spikes. Post-2023, chooser price rises despite moderate VIX — driven by JPM's stock price rising above K=$150, shifting the option from out-of-the-money to in-the-money.

**Panel 3 — Sentiment Impact Gap:** Sentiment proxy fluctuates significantly throughout with frequent large swings. Price spread shows no corresponding pattern — BSM pricing is completely unresponsive to sentiment changes. The gap is most pronounced during 2022–2024 where sentiment fluctuates significantly but price spread remains near zero.

### Benchmark Visualization

![Benchmark](../benchmark.png)

Two boxplots showing chooser price distribution across market regimes. Left panel — high VIX median ~$66 vs low VIX median ~$44, confirming clear regime separation and BSM's sensitivity to volatility. Right panel — outlier days median ~$85 vs normal days median ~$44, with outlier days forming a tight cluster suggesting extreme price moves consistently produce elevated chooser prices regardless of direction.

### Error Analysis

![Error Analysis](../error_analysis.png)

**Panel 1 — Pricing Error Over Time:** Error oscillates around zero with structured regime-dependent spikes — positive during COVID 2020 (MC overshoots analytic under fat-tailed payoffs), negative post-2020 (systematic MC underpricing during vol normalization), and increasingly negative toward 2024 as JPM moves deep in-the-money.

**Panel 2 — 60-Day Rolling MAE:** Three distinct error regimes visible — elevated MAE ~$20–30 in 2018–2019, spike to ~$45 during COVID 2020, near-zero in mid-2021 as vol normalizes, second spike ~$35 during 2022 rate hikes, then rising sharply to ~$50+ in 2023–2024 as moneyness drifts. Confirms BSM errors are structured and regime-dependent, not random.

---

## Deliverables

- **`notebooks/validation.ipynb`** — attached
- **`docs/validation_report.md`** — attached
- **`docs/bsm_benchmark.md`** — attached
- **`src/bsm_chooser.py`** — attached
