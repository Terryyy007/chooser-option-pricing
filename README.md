# Advanced Chooser Option Pricing Model

This repository contains the data foundation for a chooser-option pricing project using JPM market data, Treasury yields, VIX, and dividends.

## Week 2 data policy

- Unadjusted efinance prices (`fqt=0`) preserve the nominal JPM spot used by option-pricing models.
- Forward-adjusted efinance prices (`fqt=1`) drive returns, momentum, and realized-volatility features.
- JPM trading dates are the master calendar.
- Treasury and VIX values are forward-filled for at most five trading days; future data is never backfilled.
- JPM news sentiment comes from Alpha Vantage's ticker-level sentiment score.
- News published at or after 16:00 America/New_York is assigned to the next JPM trading day.

## Setup

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create `.env` from `.env.example` and add the FRED and Alpha Vantage API keys. Keep `.env` private.

## Build the dataset

Download the raw inputs, including separate nominal/adjusted JPM prices and JPM news sentiment:

```bash
python scripts/pull_raw_data.py
```

Build and validate the Week 2 datasets:

```bash
python scripts/preprocess_data.py
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

Generated outputs:

- `data/processed/chooser_features_full_2018_2024.csv`
- `data/processed/chooser_features_model_ready_2018_2024.csv`
- `data/processed/data_quality_report.json`

The processing parameters are in `config/preprocessing.json`; feature definitions are in `docs/feature_dictionary.md`.

## Automation

`.github/workflows/data_pipeline.yml` runs every Monday at 06:00 UTC and can also be started manually. Add `FRED_API_KEY` and `ALPHA_VANTAGE_API_KEY` as GitHub Actions secrets. Generated datasets are uploaded as a workflow artifact rather than committed to the repository.
