# Week 2 Feature Dictionary

## Data policy

- Each row represents information available at the JPM market close on that date.
- `raw_close` is the nominal close from the selected price provider and is the future BSM/chooser spot-price input.
- `adjusted_close` includes the provider's corporate-action adjustment and is used only for returns, momentum, and realized volatility.
- Treasury yields and VIX are aligned to JPM trading days and forward-filled for at most five trading days. Future observations are never backfilled.
- A non-dividend date has `dividend=0`.
- JPM sentiment uses Alpha Vantage's ticker-level signed score, weighted by ticker relevance.
- News timestamps are converted from UTC to America/New_York. News published before 16:00 is assigned to that trading day; news at or after 16:00, on weekends, or on market holidays is assigned to the next trading day.
- The weighted signed daily score is transformed from `[-1, 1]` to `[0, 1]`. A no-news day receives `0.5` together with `jpm_has_news=0` and `jpm_news_count=0`.
- `jpm_sentiment_available` distinguishes a genuinely observed no-news day from a date outside the cached Alpha Vantage coverage. This is necessary because the free API cannot rebuild the entire archive every week.

## Model features

| Feature | Definition | Unit |
| --- | --- | --- |
| `daily_return` | One-day percentage change in adjusted close | decimal |
| `log_return` | Log of adjusted close divided by its one-day lag | decimal |
| `volume_change` | One-day percentage change in nominal volume | decimal |
| `price_momentum_5d` | Five-trading-day adjusted-price return | decimal |
| `price_momentum_20d` | Twenty-trading-day adjusted-price return | decimal |
| `realized_vol_5d` | Five-day standard deviation of log returns, annualized by sqrt(252) | decimal |
| `realized_vol_20d` | Twenty-day annualized realized volatility | decimal |
| `realized_vol_60d` | Sixty-day annualized realized volatility | decimal |
| `volume_zscore_20d` | Volume minus its 20-day mean, divided by its 20-day standard deviation | z-score |
| `vix_close` | CBOE VIX close from FRED | index points |
| `vix_change_5d` | Five-trading-day percentage change in VIX | decimal |
| `jpm_vix_corr_20d` | Rolling correlation between JPM daily return and daily VIX change | correlation |
| `jpm_vix_corr_60d` | Sixty-day version of JPM-VIX correlation | correlation |
| `treasury_3m` | Three-month Treasury constant-maturity yield | percentage points |
| `treasury_1y` | One-year Treasury constant-maturity yield | percentage points |
| `treasury_10y` | Ten-year Treasury constant-maturity yield | percentage points |
| `term_spread_10y_3m` | Ten-year yield minus three-month yield | percentage points |
| `rate_momentum_5d` | Five-day difference in the ten-year Treasury yield | percentage points |
| `dividend_ttm` | Sum of JPM dividends over the previous 252 trading rows | USD/share |
| `dividend_yield_ttm` | Trailing dividend divided by nominal close | decimal |
| `jpm_sentiment_score` | Relevance-weighted Alpha Vantage JPM sentiment transformed to 0-1 | score |
| `jpm_news_count` | Number of JPM articles mapped to the trading day | count |
| `jpm_has_news` | Whether at least one JPM article was mapped to the trading day | binary |
| `jpm_sentiment_available` | Whether the date falls inside a successfully requested news interval | binary |

## Diagnostic columns

`return_outlier_flag` and `volume_outlier_flag` identify full-sample 1.5-IQR outliers for review. They are diagnostics, not model features, because their thresholds use the entire Week 2 sample. Extreme observations are retained rather than silently deleted.

`jpm_sentiment_signed` preserves the daily score on the original `[-1, 1]` scale, and `jpm_news_relevance_sum` records the total Alpha Vantage relevance weight. These are retained for audit but are not part of the first model feature list.

`chooser_features_full.csv` preserves warm-up rows with expected rolling-feature gaps. `chooser_features_model_ready.csv` removes rows with incomplete model features. Both are rebuilt weekly through the latest completed Friday.
