# Week 4 - BSM Performance Benchmark

## Benchmark definition

- Prediction: Week 3 paper-rule Monte Carlo, 500,000 paths.
- Reference actual price: optimal-choice risk-neutral Monte Carlo,
  1,000,000 antithetic paths.
- Contract: strike 150, choice time 0.5 years, maturity 1 year.
- Inputs: JPM nominal close, 1-year Treasury rate, 20-day realized volatility,
  and trailing dividend yield.
- Sample: 101 approximately monthly dates from 2018-03-29 through 2026-07-09,
  including the 2021-08-23 paper anchor.

## Performance

| Metric | Value |
|---|---:|
| MAE | 0.044873 |
| RMSE | 0.062522 |
| Mean error | -0.007458 |
| Maximum absolute error | 0.191725 |
| R-squared | 0.999998 |

High-VIX RMSE is 0.077205 versus 0.057180 in normal regimes. Sentiment-
unavailable RMSE is 0.108449 versus 0.045713 when sentiment coverage is
available; this is a descriptive split, not a causal sentiment estimate.

## Reproducibility

- Configuration: `config/week4_baseline.json`
- Pricing implementation: `scripts/chooser_bsm.py`
- Evaluator: `scripts/evaluate_week4_monte_carlo.py`
- Row-level output: `week 4 results/monte_carlo_evaluation.csv`
- Metrics: `week 4 results/week4_monte_carlo_metrics.json`
- Tests: `tests/test_chooser_bsm.py`, `tests/test_week4_baseline.py`

The reference actual price is simulated and therefore measures numerical and
rule-specification error inside the BSM/GBM framework. It is not an observed
market transaction price.
