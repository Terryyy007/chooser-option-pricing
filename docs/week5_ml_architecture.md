# Week 5 Machine-Learning Architecture

## Objective

Week 5 implements two deliberately separate chooser-option pricing routes while preserving the Week 2 information set and the Week 3 pricing conventions.

```mermaid
flowchart LR
    A[Week 2 features at date t] --> B[Route 1 Random Forest]
    B --> C[Forecast t+1 to t+20 realized volatility]
    C --> D[BSM simple chooser closed form]
    D --> E[Route 1 price]
    A --> F[Route 2 Gradient Boosting]
    G[Nominal JPM close at date t] --> F
    F --> H[Direct Monte Carlo price estimate]
    I[Future 20-day realized volatility] --> J[Optimal-boundary Monte Carlo]
    G --> J
    J --> K[Supervised price label]
    K --> F
```

The future volatility and Monte Carlo label are targets only. They never enter either route as predictors.

## Shared information set

The model uses the 24 fields documented in `docs/feature_dictionary.md`. `raw_close` is added only as the contractual spot state for Route 2 and for BSM pricing. Diagnostic IQR flags, adjusted price levels, the signed audit sentiment field, future volatility, BSM prices, and Monte Carlo uncertainty fields are excluded from model inputs.

## Targets

Route 1 predicts annualized realized volatility over trading days t+1 through t+20:

\[
\sigma^{20F}_t = \sqrt{\frac{252}{20}\sum_{i=1}^{20}r_{t+i}^2}.
\]

The strictly positive volatility target is modeled in log space and exponentiated before pricing.

Route 2 predicts the optimal-choice, antithetic Monte Carlo price. The model is trained on `log(actual_mc_price / 150)` and transformed back to dollars after prediction. This stabilizes the long-tailed target without changing the source label.

## Monte Carlo label definition

For every eligible valuation date:

- spot is the nominal JPM close;
- risk-free rate is the 1-year Treasury yield divided by 100;
- dividend yield is the trailing-12-month dividend yield;
- volatility is the future 20-day realized-volatility target;
- strike is USD 150;
- choice time is 0.5 years;
- final maturity is 1.0 year;
- the chooser decision uses the optimal no-arbitrage boundary;
- the label is the mean discounted payoff from 100,000 antithetic paths.

Common random numbers are reused across dates. Every label retains its Monte Carlo standard error and 95% confidence interval. The simple-chooser closed form is not substituted for the Route 2 label.

## Chronological split

The 1,681 labeled observations use a chronological 70%/15%/15% split with a 20-trading-day purge gap at both boundaries:

| Partition | Observations | Dates |
| --- | ---: | --- |
| Train | 1,156 | 2018-03-29 to 2022-10-28 |
| Validation | 232 | 2022-11-29 to 2023-10-31 |
| Test | 253 | 2023-11-30 to 2024-12-02 |
| Purged | 40 | Boundary rows excluded from modeling |

The test set remains unused during Week 5. Preprocessing and constant-column removal are fitted inside each scikit-learn pipeline.

## Initial models

Route 1 uses `RandomForestRegressor` with 600 trees, depth 8, minimum leaf size 10, and 70% feature sampling. Route 2 uses `GradientBoostingRegressor` with Huber loss, 300 stages, depth 3, learning rate 0.03, minimum leaf size 10, and 80% row subsampling.

## Reproduction

```bash
python scripts/generate_week5_mc_labels.py
python scripts/train_week5_models.py
```

Configuration is centralized in `config/week5_ml.json`.
