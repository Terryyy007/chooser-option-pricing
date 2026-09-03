# Week 7 Route 1 Sensitivity and Historical Worst-Case Analysis

## Purpose

Week 7 combines a controlled input-sensitivity experiment with a leakage-safe evaluation on genuine historical stress dates. The selected Route 1 pipeline predicts future 20-day realized volatility with a Random Forest and passes that prediction to the BSM simple-chooser formula.

The price target remains the project's Monte Carlo chooser-price label. It is a reproducible numerical benchmark, not an observed market transaction price.

## One-at-a-time sensitivity

The sensitivity experiment is unchanged. It uses the saved Week 6 final Route 1 model, holds 23 inputs at their train-plus-validation medians, and moves the remaining feature through its development-set P10, P25, P50, P75, and P90 values. The fixed paper contract is spot 156.70 USD, strike 150.00 USD, risk-free rate 0.15%, dividend yield 2.33%, choice time 0.50 years, and maturity 1.00 year.

The median-feature baseline produces a predicted volatility of **20.7476%** and a chooser price of **21.5346 USD**. The five largest maximum absolute price effects remain:

| Rank | Feature | Maximum absolute price change | Maximum absolute percentage change |
| ---: | --- | ---: | ---: |
| 1 | `treasury_1y` | 3.4003 USD | 15.79% |
| 2 | `vix_close` | 3.2341 USD | 15.02% |
| 3 | `treasury_10y` | 3.2212 USD | 14.96% |
| 4 | `dividend_yield_ttm` | 2.3498 USD | 10.91% |
| 5 | `treasury_3m` | 1.6039 USD | 7.45% |

These curves describe fitted-model dependence, not causal effects.

## Historical worst-case rules

The earlier synthetic joint shock has been replaced by deterministic filters over the 2018-2024 modeling dataset:

- **Volatility spike:** `vix_change_5d >= 0.50`, meaning VIX rose at least 50% over five trading days.
- **Rate spike:** the 1-year Treasury yield is at least 2.00 percentage points above its trailing 126-trading-day low.
- Volatility hits no more than 10 trading-day positions apart share an event ID. Consecutive rate hits share an event ID.
- A date can belong to both event classes; it is counted once in the overall group and in both relevant class summaries.

The rules identify the February-March 2020 COVID market shock, the 2022 rate-hiking period, and the August 2024 volatility shock without hard-coding their calendar dates.

## Walk-forward evaluation

The saved final pickle is not used to score earlier training-period events. Instead, the analysis locks the Week 6 selected Route 1 structure and tuned hyperparameters and performs monthly expanding-window refits:

1. Group candidate stress dates by calendar month.
2. End the month's training window 20 trading rows before its first stress date so every training target's forward 20-day window is complete before evaluation begins.
3. Require at least 252 training observations.
4. Predict every eligible stress date in that month.
5. Price the option with that date's JPM spot, 1-year Treasury rate, dividend yield, and the existing chooser contract.
6. Compare Route 1 with the deployable current-realized-volatility BSM baseline.

Of 155 filtered dates, 153 are eligible. The two October 2018 observations are retained in the detail CSV with an exclusion reason because less than one trading year of training history was available.

## Results

| Group | Dates | Events | Route 1 price MAE | Current-vol BSM MAE | Route 1 MAE improvement | Route 1 price RMSE | Current-vol BSM RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All worst-case dates | 153 | 11 | 7.5980 | 7.4651 | -1.78% | 17.9184 | 16.7104 |
| Volatility spikes | 24 | 9 | 29.5842 | 25.2469 | -17.18% | 43.8650 | 40.1850 |
| Rate spikes | 129 | 2 | 3.5075 | 4.1569 | +15.62% | 4.7777 | 5.5455 |

Route 1 improves materially during the identified rate-spike regime but underperforms the current-volatility baseline during abrupt volatility spikes. The overall result is therefore slightly worse than the baseline because the volatility episodes generate much larger pricing errors. This is a concrete failure mode: the tree model trained only on information available before each event does not adjust quickly enough to sudden volatility transitions.

Detailed volatility MAE, RMSE, QLIKE, price R2, and improvement measures are stored in `week 7 results/worst_case_summary.csv`. Every filtered date, training cutoff, prediction, price, error, and exclusion reason is stored in `week 7 results/worst_case_analysis.csv`.

## Limitations

1. Event rules are transparent research conventions; they are not universal definitions of market stress.
2. Rate-spike observations are concentrated in one extended 2022 tightening regime and are serially correlated.
3. Monthly refitting is deliberately conservative within each event month; it does not use labels that become available partway through that month.
4. Monte Carlo labels inherit the project's GBM/BSM assumptions and are not real chooser-option trades.
5. One-at-a-time sensitivity vectors can combine feature values that never occurred together historically.

## Reproduction

```powershell
python scripts\analyze_week7.py
python -m unittest tests.test_week7_analysis -v
```

Configuration is in `config/week7_analysis.json` and implementation is in `scripts/analyze_week7.py`.
