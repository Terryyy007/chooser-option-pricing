# Week 6 Model Training, Tuning, and Comparison

## Experimental protocol

Hyperparameters were selected on the training partition with five-fold `TimeSeriesSplit` and a 20-trading-day gap. After selection, each route was refitted on the combined training and validation partitions. The sealed test set contains 253 observations from 2023-11-30 through 2024-12-02 and was evaluated once.

## Selected models

Route 1 Random Forest:

```text
n_estimators=600
max_depth=8
min_samples_leaf=5
max_features=sqrt
```

Route 2 Gradient Boosting:

```text
n_estimators=200
max_depth=2
min_samples_leaf=5
learning_rate=0.01
loss=huber
subsample=1.0
```

## Sealed test results

| Model | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: |
| Current-volatility BSM baseline | 2.6803 | 3.8104 | 0.9681 |
| Route 1: Random Forest + BSM | **2.2274** | **3.3224** | **0.9758** |
| Route 2: direct Gradient Boosting | 33.3117 | 38.4176 | -2.2386 |
| Future-volatility BSM oracle, diagnostic only | 0.0843 | 0.1108 | 1.0000 |

Route 1 reduced MAE by 16.9% and RMSE by 12.8% relative to the deployable current-volatility BSM baseline. Its future-volatility forecast itself remained difficult (`R2=-0.0663`), but the nonlinear chooser price map dampened enough volatility error to improve price accuracy.

Route 2 failed out of sample. The test chart shows its prediction flattening around USD 20-26 while the Monte Carlo label rises above USD 100. A tree ensemble cannot extrapolate price levels beyond the training support, and 2024 JPM spot prices moved well above the development-period range. Route 2 is therefore not approved for deployment in its present fixed-contract, single-asset form.

## Regime findings

- In the 20 test observations above the training-period 80th percentile of realized 20-day volatility, Route 1 achieved MAE 0.1625 versus 6.1153 for the baseline.
- In the other 233 observations, Route 1 and the baseline were close: MAE 2.4046 versus 2.3854.
- The VIX-high subgroup contains only three observations and is too small for a stable conclusion.
- The no-news subgroup contains only eight observations and is also too small for a strong inference.

All regime thresholds were estimated using the training partition only.

## Interpretability

Route 1's leading mean absolute SHAP contributors were VIX close, trailing dividend yield, the 3-month Treasury yield, the 1-year Treasury yield, the 10-year Treasury yield, and 60/20-day realized volatility. The ranking is economically coherent with a conditional volatility forecast, although SHAP describes the fitted model rather than causality.

Route 2 was dominated by `raw_close`, followed by the 3-month Treasury yield. Its flat out-of-support predictions demonstrate that high feature importance does not imply reliable extrapolation.

## Decision

Route 1 is the selected Week 6 model. Route 2 is retained as a documented research prototype and negative benchmark. A future Route 2 redesign should train on a Monte Carlo grid spanning multiple spot/strike ratios and maturities, or predict a financially structured residual, before it is reconsidered for deployment.

## Result artifacts

- `week 6 results/comparative_metrics.json`
- `week 6 results/regime_metrics.json`
- `week 6 results/test_predictions.csv`
- `week 6 results/tuning_results.csv`
- `week 6 results/feature_importance.csv`
- `week 6 results/plots/test_price_comparison.png`
- `week 6 results/plots/test_actual_vs_predicted.png`
- `week 6 results/plots/route1_shap_bar.png`
- `week 6 results/plots/route1_shap_beeswarm.png`
- `week 6 results/plots/route2_shap_bar.png`
- `week 6 results/plots/route2_shap_beeswarm.png`
