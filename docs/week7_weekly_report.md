# Week 7 Weekly Report

## Status

Week 7 - Advanced Analysis and Tool Development - is complete.

## Work completed

1. Reused the final Week 6 Route 1 Random Forest model without retraining it.
2. Fixed the chooser contract and base pricing parameters to the paper values: spot 156.7, strike 150, rate 0.15%, dividend yield 2.33%, choice time 0.5 years, and maturity 1 year.
3. Built a development-only median input baseline to avoid using the sealed test set for scenario design.
4. Tested all 24 Route 1 input features one at a time at their development P10, P25, P50, P75, and P90 values.
5. Recorded how each input change affects both predicted volatility and the final BSM chooser price.
6. Applied a joint extreme scenario with a 50% volatility-input spike and a 200 bp rate hike.
7. Produced detailed CSV results, ranked sensitivity results, charts, a JSON summary, tests, and a methodology report.
8. Built a Streamlit pricing prototype using the final Week 6 Route 1 model and paper-contract defaults.
9. Added editable contract inputs, latest market snapshot, sensitivity ranking, stress results, and pricing output.
10. Integrated the existing raw-data and preprocessing scripts behind one refresh command and UI button.
11. Added atomic refresh status, API preflight validation, latest-data-date reporting, and captured log summaries.
12. Added a fallback to the saved modeling dataset so the app remains usable before the first live refresh.

## Main findings

The median-feature baseline produces a Route 1 volatility forecast of 20.7476% and an option price of 21.5346 USD.

The joint stress raises the Route 1 volatility forecast to 25.0156% and the option price to 25.9956 USD. The option-price increase is 4.4610 USD, or 20.72%.

Across the one-at-a-time P10-P90 scenarios, `treasury_1y`, `vix_close`, `treasury_10y`, `dividend_yield_ttm`, and `treasury_3m` produced the largest maximum absolute price changes. These are fitted-model sensitivities and should not be interpreted as causal estimates.

## PDF requirement and deliverable locations

| Week 7 requirement in the project-plan PDF | Status | Delivered location |
| --- | --- | --- |
| Extended sensitivity analysis | Complete | `scripts/analyze_week7.py`, `config/week7_analysis.json` |
| SHAP-based/new-feature impact quantification | Complete for Route 1 input-price sensitivity; Week 6 SHAP remains the global importance reference | `week 7 results/sensitivity_analysis.csv`, `week 7 results/sensitivity_summary.csv`, `week 6 results/feature_importance.csv` |
| Extreme scenario: 50% volatility spike and 2% rate hike | Complete as one joint scenario | `week 7 results/stress_test.csv`, `week 7 results/plots/joint_stress_test.png` |
| Comprehensive sensitivity analysis report | Complete | `docs/week7_sensitivity_and_stress_report.md` |
| Supporting sensitivity visualizations | Complete | `week 7 results/plots/sensitivity_ranking.png`, `week 7 results/plots/sensitivity_curves_top9.png` |
| Pricing tool prototype | Complete | `app.py`, `scripts/week7_app_support.py` |
| Basic UI/functionality | Complete | Route 1 quote, editable paper-contract defaults, market snapshot, sensitivity and stress panels |
| Real-time data integration and auto-update | Complete as on-demand latest-completed-week refresh | `scripts/refresh_week7_data.py`, Streamlit refresh button |
| Refresh status and diagnostics | Complete | `week 7 results/data_refresh_status.json` |
| Tool and integration documentation | Complete | `docs/week7_tool_and_data_integration.md` |

## Generated files

```text
config/week7_analysis.json
scripts/analyze_week7.py
scripts/week7_app_support.py
scripts/refresh_week7_data.py
app.py
tests/test_week7_analysis.py
tests/test_week7_app.py
docs/week7_sensitivity_and_stress_report.md
docs/week7_tool_and_data_integration.md
docs/week7_weekly_report.md
week 7 results/sensitivity_analysis.csv
week 7 results/sensitivity_summary.csv
week 7 results/stress_test.csv
week 7 results/week7_summary.json
week 7 results/plots/sensitivity_ranking.png
week 7 results/plots/sensitivity_curves_top9.png
week 7 results/plots/joint_stress_test.png
week 7 results/data_refresh_status.json
```

## Verification

The Week 7 unit tests verify that the baseline uses development medians, sensitivity changes one feature at a time, and the stress scenario applies volatility and rate shocks together.

```powershell
python -m unittest tests.test_week7_analysis -v
```

Result: all 52 repository tests passed, including 8 Week 7 tests.
