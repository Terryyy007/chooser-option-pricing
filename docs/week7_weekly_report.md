# Week 7 Weekly Report

## Status

Week 7 - Advanced Analysis and Tool Development - is complete.

## Work completed

1. Retained the 24-feature one-at-a-time sensitivity analysis using the saved Week 6 final Route 1 model.
2. Replaced the synthetic joint shock with rules that identify genuine historical volatility and rate-spike dates.
3. Defined volatility spikes as VIX five-day increases of at least 50%.
4. Defined rate spikes as 1-year Treasury yields at least 200 bp above their trailing 126-trading-day low.
5. Evaluated the Week 6 selected Route 1 structure and tuned parameters with monthly expanding-window refits, a 20-day purge gap, and a 252-observation minimum history.
6. Compared Route 1 against the current-volatility BSM baseline on future volatility and Monte Carlo chooser-price labels.
7. Updated the Streamlit dashboard, results, plots, documentation, tests, and PDF report.
8. Replaced the weekly/on-demand policy with a once-daily latest-completed-market-date refresh and stale-but-usable fallback.
9. Fixed the rolling paper contract at `K=150`, `T1=0.5`, and `T2=1.0`; spot, rate, dividend yield, and model features now come from one valuation-date row unless manual scenario override is enabled.

## Main findings

The sensitivity baseline is unchanged: predicted volatility is **20.7476%** and the fixed-paper-contract chooser price is **21.5346 USD**.

The historical rules identify **155** worst-case dates. Two October 2018 dates are retained but excluded from evaluation because fewer than 252 earlier training observations were available. The **153** eligible dates include the 2020 COVID volatility shock, the 2022 rate-hiking period, and the August 2024 volatility event.

| Historical group | Dates | Route 1 price MAE | Current-vol BSM MAE | Route 1 improvement |
| --- | ---: | ---: | ---: | ---: |
| All worst-case dates | 153 | 7.5980 | 7.4651 | -1.78% |
| Volatility spikes | 24 | 29.5842 | 25.2469 | -17.18% |
| Rate spikes | 129 | 3.5075 | 4.1569 | +15.62% |

Route 1 improves on the baseline during rate spikes but performs materially worse during abrupt volatility spikes. This is the principal worst-case failure mode identified in Week 7.

## Deliverable locations

| Deliverable | Location |
| --- | --- |
| Analysis and configuration | `scripts/analyze_week7.py`, `config/week7_analysis.json` |
| Sensitivity detail and ranking | `week 7 results/sensitivity_analysis.csv`, `week 7 results/sensitivity_summary.csv` |
| Historical worst-case detail and summary | `week 7 results/worst_case_analysis.csv`, `week 7 results/worst_case_summary.csv` |
| Visualizations | `week 7 results/plots/sensitivity_ranking.png`, `sensitivity_curves_top9.png`, `worst_case_performance.png` |
| Methodology report | `docs/week7_sensitivity_and_worst_case_report.md` |
| Pricing prototype | `app.py`, `scripts/week7_app_support.py` |
| Refresh integration | `scripts/refresh_week7_data.py`, `week 7 results/data_refresh_status.json` |

## Verification

Tests cover threshold boundaries, rolling-rate logic, event merging, overlapping classifications, minimum history, purge-window construction, summary metrics, and known real-data events.

```powershell
python scripts\analyze_week7.py
python -m unittest discover -s tests -v
```

The Monte Carlo chooser price remains a simulated numerical label, not an observed market transaction price.
