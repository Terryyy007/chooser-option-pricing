# Week 5 Weekly Report

## Status

Week 5 - Machine Learning Model Design & Implementation - is complete.

## Work completed

1. Locked the information set to the 24 Week 2 model features. `raw_close` is retained only as the spot state required for pricing.
2. Added a forward 20-trading-day annualized realized-volatility target with unit-tested t+1 through t+20 alignment.
3. Implemented a chronological 70%/15%/15% split with a 20-day purge gap. The test set was not used during Week 5.
4. Extended the Week 3 Monte Carlo engine with reusable antithetic shocks and common-random-number pricing.
5. Generated 1,681 optimal-boundary Monte Carlo labels using 100,000 paths per date.
6. Implemented Route 1 with Random Forest volatility prediction followed by the existing BSM simple-chooser price.
7. Implemented Route 2 with direct Gradient Boosting prediction of the Monte Carlo chooser price.
8. Saved both initial model pipelines and validation predictions.

## Week 5 validation results

| Model | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: |
| Current-volatility BSM baseline | 4.9989 | 7.3223 | -0.1306 |
| Route 1: Random Forest + BSM | 11.8977 | 12.7859 | -2.4473 |
| Route 2: Gradient Boosting | 22.6149 | 23.6239 | -10.7684 |
| Future-volatility BSM oracle, diagnostic only | 0.1069 | 0.1138 | 0.9997 |

The validation period had materially lower volatility than the COVID-influenced training period. Both initial tree models overpredicted. This result was retained rather than changing labels after viewing validation performance. It motivated time-series tuning in Week 6.

## Deliverables

| PDF requirement | Delivered file |
| --- | --- |
| ML architecture design document | `docs/week5_ml_architecture.md` |
| Feature-engineering optimization code | `scripts/ml_common.py`, `scripts/generate_week5_mc_labels.py` |
| Initial Route 1 and Route 2 frameworks | `scripts/train_week5_models.py` |
| Initial trained pipelines | `week 5 results/models/route1_random_forest_initial.pkl`, `week 5 results/models/route2_gradient_boosting_initial.pkl` |
| Data/split audit | `week 5 results/dataset_manifest.json`, `week 5 results/split_manifest.json` |
| Initial comparison | `week 5 results/initial_metrics.json`, `week 5 results/initial_predictions.csv` |
| Feature/label documentation | `docs/week5_feature_and_label_design.md` |

## Reproduction

```bash
python scripts/generate_week5_mc_labels.py
python scripts/train_week5_models.py
python -m unittest discover -s tests -v
```
