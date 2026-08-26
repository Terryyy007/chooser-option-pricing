# Week 7 Route 1 Sensitivity and Stress Analysis

## Purpose

This analysis measures how the Week 6 selected Route 1 pricing pipeline responds to changes in market inputs. It is not another evaluation of model accuracy. No MAE, RMSE, or R2 is recalculated.

Route 1 has two stages:

1. The final Random Forest predicts future 20-day realized volatility from the 24 valuation-date features.
2. The predicted volatility is passed to the BSM simple-chooser formula to obtain the option price.

The reported changes therefore describe the behavior of the complete selected pricing pipeline.

## Fixed contract

All scenarios use the paper's parameters from `config/week3_bsm_chooser.json`:

| Parameter | Value |
| --- | ---: |
| Spot | 156.70 USD |
| Strike | 150.00 USD |
| Risk-free rate | 0.15% |
| Dividend yield | 2.33% |
| Paper volatility reference | 28.20% |
| Choice time | 0.50 years |
| Final maturity | 1.00 year |

The paper volatility is retained in the configuration for traceability. Route 1 replaces it with the Random Forest volatility prediction when producing each scenario price.

## Baseline market state

The input baseline is the median of each feature over the Week 6 development sample (train plus validation). The sealed test set is not used to define scenarios. At this baseline:

- Route 1 predicted volatility: **20.7476%**
- BSM chooser price: **21.5346 USD**

Using marginal medians creates a stable reference state, although the combined vector is synthetic and need not correspond to one historical day.

## One-at-a-time sensitivity method

For each of the 24 Route 1 features:

1. Hold the other 23 features at their development medians.
2. Set the selected feature to its development P10, P25, P50, P75, and P90 values.
3. Run the final Week 6 Random Forest.
4. Pass the predicted volatility into the fixed-paper-contract BSM chooser formula.
5. Record the predicted volatility, option price, and changes from baseline.

Repeated quantile values are removed for binary or low-cardinality features. This is a model sensitivity experiment: it shows what the fitted pipeline does under controlled input changes, not a causal effect of the feature on market prices.

## Main sensitivity result

The largest maximum absolute price changes over the P10-P90 experiment were:

| Rank | Feature | Maximum absolute price change | Maximum absolute percentage change |
| ---: | --- | ---: | ---: |
| 1 | `treasury_1y` | 3.4003 USD | 15.79% |
| 2 | `vix_close` | 3.2341 USD | 15.02% |
| 3 | `treasury_10y` | 3.2212 USD | 14.96% |
| 4 | `dividend_yield_ttm` | 2.3498 USD | 10.91% |
| 5 | `treasury_3m` | 1.6039 USD | 7.45% |

The complete ranking is in `week 7 results/sensitivity_summary.csv`; every evaluated point is in `week 7 results/sensitivity_analysis.csv`.

Random Forest response curves can be stepwise and non-monotonic. A large one-at-a-time change indicates strong fitted-model dependence within the observed development range; it does not establish economic causality.

## Joint stress test

The stress test applies both PDF shocks in the same scenario:

- Multiply `realized_vol_5d`, `realized_vol_20d`, `realized_vol_60d`, and `vix_close` by 1.50.
- Add 200 bp to `treasury_3m`, `treasury_1y`, and `treasury_10y` model inputs.
- Add 200 bp to the risk-free rate used by the BSM pricing stage.
- Keep spot, strike, dividend yield, choice time, maturity, and all other model features fixed.

| Scenario | Predicted volatility | Option price | Price change | Percentage change |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 20.7476% | 21.5346 | 0.0000 | 0.00% |
| Joint volatility spike and rate hike | 25.0156% | 25.9956 | +4.4610 | +20.72% |

This change includes both channels in Route 1: the shocked inputs change the Random Forest volatility forecast, while the rate hike also changes the BSM discounting and choice boundary.

## Limitations

1. One-at-a-time scenarios intentionally break observed feature correlations.
2. The combined stress may lie partly outside the Random Forest training support; tree models extrapolate by terminal leaves.
3. Results describe the fitted model, not realized profit and loss or a market transaction price.
4. Fixed paper parameters support clean comparison but do not represent a live JPM contract.
5. A 50% VIX increase and a 50% realized-volatility increase are a transparent stress convention, not a claim that they move identically in markets.

## Reproduction

```powershell
python scripts\analyze_week7.py
python -m unittest tests.test_week7_analysis -v
```

Configuration is in `config/week7_analysis.json` and the implementation is in `scripts/analyze_week7.py`.
