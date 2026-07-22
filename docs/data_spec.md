# Week 1 Data Requirement Specification

## Project Scope

This project uses JPMorgan Chase stock data and U.S. macro/market indicators to support chooser option pricing research. Week 1 focuses on raw data collection only. Cleaning, alignment, feature engineering, and model validation are handled in later weeks.

## Time Range

- Start date: 2018-01-01
- End date: Friday of the latest fully completed week (dynamic)
- Frequency: Daily
- Main ticker: JPM

## Data Sources

| Data Type | Source | API Key Required | Purpose |
| --- | --- | --- | --- |
| JPM nominal and adjusted OHLCV prices | efinance, with Yahoo Finance fallback | No | Nominal spot for pricing; adjusted prices for return features |
| JPM dividends | Alpha Vantage DIVIDENDS | Yes | Dividend adjustment and later feature engineering |
| JPM news sentiment | Alpha Vantage NEWS_SENTIMENT | Yes | Company-specific daily sentiment features |
| Treasury yields | FRED | Yes | Risk-free rate proxy and rate momentum features |
| VIX | FRED | Yes | Market volatility proxy |

## Raw Data Files

The Week 1 scripts generate the following files:

| File | Description |
| --- | --- |
| `data/raw/jpm_prices.csv` | JPM nominal daily OHLCV |
| `data/raw/jpm_prices_adjusted.csv` | JPM corporate-action-adjusted daily OHLCV |
| `data/raw/jpm_dividends.csv` | JPM dividend payment dates and amounts |
| `data/raw/jpm_news_sentiment.csv` | JPM news with Alpha Vantage relevance and ticker sentiment scores |
| `data/raw/jpm_news_coverage.json` | Successfully requested news intervals and API cap status |
| `data/raw/treasury_rates.csv` | 3-month, 1-year, and 10-year Treasury yields from FRED |
| `data/raw/vix.csv` | Daily VIX close values from FRED |
| `data/raw/data_window.json` | Requested start/end dates and generation timestamp |

## FRED Series

| Series ID | Name | Saved Column |
| --- | --- | --- |
| `DGS3MO` | 3-Month Treasury Constant Maturity Rate | `treasury_3m` |
| `DGS1` | 1-Year Treasury Constant Maturity Rate | `treasury_1y` |
| `DGS10` | 10-Year Treasury Constant Maturity Rate | `treasury_10y` |
| `VIXCLS` | CBOE Volatility Index: VIX | `vix_close` |

## Week 1 Success Criteria

- FRED API key is stored locally in `.env`.
- The price downloader can use efinance or automatically switch to Yahoo Finance, and the FRED connection can be tested.
- Raw JPM prices, dividends, Treasury rates, and VIX data can be saved as CSV files.
- The raw data files are not cleaned or overwritten by preprocessing logic.
- Nominal and adjusted JPM prices are stored separately so option spot and return features cannot be mixed accidentally.
- Weekly Actions restore the previous raw-data artifact and request only the newest news week, avoiding a full Alpha Vantage archive rebuild and its daily request limit.
