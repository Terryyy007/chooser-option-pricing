# Week 6 Weekly Report

## Status

Week 6 - Model Training, Tuning & Comparison - is complete.

## Work completed

1. Added five-fold time-series cross-validation with a 20-trading-day gap.
2. Tuned the selected Random Forest and Gradient Boosting models without using the test set.
3. Refit final pipelines on 1,388 training-plus-validation observations.
4. Evaluated both routes once on the sealed 253-observation test set.
5. Compared both routes with the current-volatility BSM baseline and a non-deployable future-volatility oracle.
6. Produced VIX, realized-volatility, and news-regime diagnostics using training-only thresholds.
7. Saved final pickle models, predictions, tuning traces, metrics, SHAP tables, and six plots.
8. Selected Route 1 for continued development; rejected Route 2 for deployment because of out-of-support failure.

## Main result

Route 1 achieved test MAE 2.2274, RMSE 3.3224, and R2 0.9758. Relative to the current-volatility BSM baseline, this is a 16.9% MAE reduction and a 12.8% RMSE reduction.

Route 2 achieved MAE 33.3117 and failed to extrapolate the higher 2024 JPM spot-price regime. The model and its diagnostics are preserved because this is an important research finding, not a pipeline error.

## Deliverables

| PDF requirement | Delivered file |
| --- | --- |
| Trained ML models (pickle) | `week 6 results/models/route1_random_forest_final.pkl`, `week 6 results/models/route2_gradient_boosting_final.pkl` |
| Hyperparameter optimization | `scripts/tune_week6_models.py`, `config/week6_tuning.json`, `week 6 results/tuning_results.csv` |
| Comparative analysis report | `docs/week6_comparative_analysis.md` |
| MAE/RMSE/R2 metrics | `week 6 results/comparative_metrics.json` |
| Regime comparison | `week 6 results/regime_metrics.json` |
| Feature importance data | `week 6 results/feature_importance.csv` |
| SHAP plots | `week 6 results/plots/route1_shap_bar.png`, `route1_shap_beeswarm.png`, `route2_shap_bar.png`, `route2_shap_beeswarm.png` |
| Out-of-sample comparison plots | `week 6 results/plots/test_price_comparison.png`, `test_actual_vs_predicted.png` |
| Final test predictions | `week 6 results/test_predictions.csv` |

## Reproduction

```bash
python scripts/tune_week6_models.py
python scripts/explain_week6_models.py
python -m unittest discover -s tests -v
```
