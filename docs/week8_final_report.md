# Advanced Chooser Option Pricing Model with Real-World Data and Machine Learning

## Executive summary

This eight-week project reproduces a simple European chooser option, builds a multi-source JPMorgan feature pipeline, compares a current-volatility Black-Scholes-Merton (BSM) benchmark with two machine-learning routes, and delivers a research dashboard. The selected hybrid route predicts future 20-day realized volatility with a Random Forest and passes that forecast into the BSM chooser formula. On the 253-date sealed chronological test set, its price MAE is USD 2.2274 versus USD 2.6803 for current-volatility BSM, a 16.9% reduction. Direct Gradient Boosting is rejected: its MAE is USD 33.3117 and R-squared is -2.2386.

All supervised price evaluation uses an optimal-boundary Monte Carlo numerical label. It is not an observed chooser-option transaction price. The final dashboard and results are therefore research artifacts, not executable market quotes or investment advice.

## Contract and project architecture

The holder chooses at `T1 = 0.5` years whether the contract becomes a European call or put with common strike `K = USD 150` and maturity `T2 = 1.0` year. The final tool preserves this paper contract. On each valuation date, spot, one-year Treasury rate, dividend yield, and the machine-learning features come from one complete row.

The workflow is: market and alternative data -> aligned daily features -> BSM and optimal-boundary Monte Carlo -> two machine-learning routes -> chronological evaluation -> sensitivity and stress testing -> dual-pricing dashboard.

## Data and leakage controls

The model uses 24 valuation-date features covering returns, momentum, volume, realized volatility, VIX, JPM-VIX correlations, Treasury rates, the term spread, dividends, and JPM news sentiment. Nominal close is reserved for pricing state; adjusted close is used for return features. Macroeconomic series are forward-filled only from past observations, news released after the close is mapped to the next trading day, and missing historical sentiment coverage is distinguished from a covered day with no news.

The modeling sample contains 1,156 training observations, a 20-day purge, 232 validation observations, another 20-day purge, and 253 sealed test observations from 2023-11-30 through 2024-12-02. Week 6 uses five-fold `TimeSeriesSplit` with a 20-day gap. Preprocessing is contained inside each scikit-learn pipeline.

## Traditional pricing and numerical validation

The implementation includes European BSM call and put prices, a simple chooser closed form, paper-rule Monte Carlo, and optimal-boundary Monte Carlo. The correct choice boundary is `K exp(-(r-q)(T2-T1))`. With the paper parameter anchor and 500,000 paths, the reproduced paper-rule price is USD 29.2265 with Monte Carlo standard error USD 0.0435.

Week 4 compares the simplified paper rule with a one-million-path optimal-boundary numerical reference across 101 dates. MAE is USD 0.0449 and RMSE USD 0.0625. This is a numerical-model comparison within risk-neutral GBM, not a comparison with market trades.

## Week 5-6 machine-learning design

Route 1 predicts future 20-day realized volatility in log space with a Random Forest, clips the recovered forecast to a defensible positive range, and passes it into the BSM chooser formula. This preserves positivity, spot scaling, discounting, and the basic no-arbitrage structure.

Route 2 directly predicts `log(MC price / 150)` with Gradient Boosting using nominal spot plus the 24 daily features. It is a deliberately more flexible end-to-end alternative, but it must learn from data relationships that Route 1 receives from the pricing formula.

## Comparative results

| Model | MAE | RMSE | R-squared |
| --- | ---: | ---: | ---: |
| Current-volatility BSM | 2.6803 | 3.8104 | 0.9681 |
| Random Forest volatility + BSM | 2.2274 | 3.3224 | 0.9758 |
| Direct Gradient Boosting | 33.3117 | 38.4176 | -2.2386 |
| Future-volatility BSM oracle | 0.0843 | 0.1108 | 1.0000 |

The oracle is diagnostic and unavailable at quote time. Route 1 reduces overall MAE by approximately 16.9% and RMSE by 12.8% relative to the deployable BSM benchmark.

## Why direct Gradient Boosting failed

The failure is caused primarily by a chronological price-level range shift combined with the inability of ordinary regression trees to extrapolate beyond learned leaf values. Development spot reaches only USD 171.78, while test spot reaches USD 250.29. On the test set, the Monte Carlo label is correlated 0.993 with spot and spans USD 15.10 to USD 102.20. Direct GBDT predictions occupy only USD 18.83 to USD 26.38 and form a visible plateau as JPM appreciates.

This does not show that all boosting algorithms fail. It shows that this direct, fixed-contract, raw-price specification fails under this chronological split. Secondary contributors are a small single-underlying sample, non-stationarity, lack of cross-sectional strike and maturity variation, and a synthetic label generated by a pricing model whose structure the end-to-end learner discards.

## Week 7 sensitivity and historical stress

The one-at-a-time analysis perturbs all 24 features over development-set P10 to P90 while holding the paper contract fixed. The largest fitted price effects come from the one-year Treasury rate, VIX, the ten-year Treasury rate, dividend yield, and the three-month Treasury rate.

Historical rules identify VIX five-day increases of at least 50% and one-year Treasury increases of at least 200 basis points above a trailing 126-day low. There are 153 leakage-safe evaluated dates. Route 1 improves MAE by 15.62% on rate-spike dates but worsens it by 17.18% on volatility-spike dates. Abrupt volatility transitions are the selected model's principal stress weakness.

## Week 8 tool and uncertainty display

The final Streamlit tool displays current-volatility BSM and hybrid RF + BSM side by side, together with the predicted volatility, same-date market snapshot, Week 6 price trends, metrics, sensitivity, historical stress results, and data-refresh status.

The historical error margin is the conservative observed 90th percentile of absolute Week 6 test residuals: USD 6.6576 for BSM and USD 4.2633 for the hybrid. It is explicitly labeled as an empirical residual band, not a confidence interval. A support guard compares spot and all 24 model features with train-plus-validation min/max ranges. A breach does not suppress either quote; it warns the user to prefer the structural benchmark and treat the hybrid output as experimental.

## Additional data priorities

First priority is a licensed JPM vanilla-option panel with bid and ask quotes, trade prices and sizes, implied volatility, Greeks, strike, expiry, volume, open interest, and underlying bid-ask context. These fields would support an arbitrage-filtered implied-volatility surface, liquidity-aware labels, and validation against observable instruments. Cboe DataShop documents these fields, but licensing and redistribution conditions must be respected.

Second priority is forward-looking cross-asset state: VIX9D, VIX, VIX3M, VVIX, SKEW, the full Treasury curve, credit spreads, and volatility term-structure slopes. Third priority is intraday realized measures and jumps, order-flow and spread statistics, earnings dates and earnings surprises, analyst dispersion, and timestamped text embeddings. Paid or unavailable sources must never be presented as data already used by the project.

## Integrating ML with traditional pricing

1. Forecast future volatility or an implied-volatility surface, then price with BSM, Heston, local volatility, or Monte Carlo.
2. Learn a residual on normalized moneyness, maturity, baseline price, and Greeks, with monotonicity, convexity, boundary, and calendar constraints.
3. Gate BSM, stochastic-volatility, and residual-correction models by a leakage-safe regime classifier, with a deterministic OOD fallback.
4. Train a neural surrogate on a broad synthetic parameter grid to accelerate Heston or rough-volatility Monte Carlo calibration rather than replace risk-neutral structure.
5. Use LSTM, TCN, or Transformer surface-factor dynamics only after obtaining a sufficiently long, clean option panel.

Evaluation should use rolling-origin splits, purge periods matched to every target horizon, strike/maturity holdouts, volatility-regime reporting, price and implied-volatility errors, hedge P&L, bid-ask-normalized error, static-arbitrage checks, and explicit uncertainty coverage.

## Conclusion and limitations

The main result is architectural: machine learning adds value when it estimates a difficult state variable while the financial pricing map remains explicit. The direct GBDT route fails because the test regime leaves its price support and the tree ensemble cannot extrapolate the dominant level effect. The Week 8 dashboard makes this distinction operational through dual pricing, empirical error bands, model-age disclosure, and OOD warnings.

The remaining gaps are observed chooser prices, a JPM implied-volatility surface, intraday information, discrete hedging and transaction costs, stochastic volatility and jumps, and prospective validation of interval coverage. The deliverables are suitable for research and education only.

## References

- Huang, Z., Wang, X., and Wan, W. (2021). *Exploration of JPMorgan Chooser Option Pricing*.
- Rubinstein, M. (1991). *Chooser Options*.
- Hull, J. C., and White, A. (1987). *The Pricing of Options on Assets with Stochastic Volatilities*.
- Bakshi, G., Cao, C., and Chen, Z. (1997). *Empirical Performance of Alternative Option Pricing Models*.
- Gu, S., Kelly, B., and Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning*.
- Cboe DataShop. *Option Trades*: https://datashop.cboe.com/option-trades
- Cboe DataShop. *Option Intervals*: https://datashop.cboe.com/data-product-replacement-option-intervals-combines-nbbo-bbo-quotes-calcs-into-one-product
- Cboe Global Indices. *Volatility Index Methodology*: https://cdn.cboe.com/api/global/us_indices/governance/Volatility_Index_Methodology_Selected_SPX_Target_Expected_Volatility_Term_Indices.pdf
- Ackerer, D., Tagasovska, N., and Vatter, T. (2020). *Deep Smoothing of the Implied Volatility Surface*: https://arxiv.org/abs/1906.05065
- Bayer, C. and Stemper, B. (2019). *Deep Calibration of Rough Stochastic Volatility Models*: https://arxiv.org/abs/1810.03399
