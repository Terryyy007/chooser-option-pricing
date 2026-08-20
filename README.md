# Advanced Chooser Option Pricing Model

This repository contains the data foundation for a chooser-option pricing project using JPM market data, Treasury yields, VIX, and dividends.

## Weeks 5-6 machine-learning models

Generate the daily Monte Carlo labels and initial Week 5 models:

```bash
python scripts/generate_week5_mc_labels.py
python scripts/train_week5_models.py
```

Tune, evaluate, and explain the final Week 6 models:

```bash
python scripts/tune_week6_models.py
python scripts/explain_week6_models.py
```

Route 1 uses Random Forest to forecast future 20-day realized volatility and passes that forecast to the BSM simple-chooser model. Route 2 uses Gradient Boosting to predict the optimal-boundary Monte Carlo price directly. The sealed Week 6 test selected Route 1: MAE 2.2274, RMSE 3.3224, and R2 0.9758. See `docs/week5_weekly_report.md` and `docs/week6_weekly_report.md` for deliverables and file locations.

## Week 4 BSM performance baseline

Run the supervisor-approved Monte Carlo evaluation:

```bash
python scripts/evaluate_week4_monte_carlo.py
```

The Week 3 paper-rule prediction uses 500,000 paths. The reference actual price
uses 1,000,000 antithetic paths and the optimal no-arbitrage choice boundary.
The current 101-observation evaluation reports MAE 0.044873 and RMSE 0.062522.

The optional market-replication extension can be run when historical JPM option
data is available:

```bash
python scripts/pull_jpm_options.py
python scripts/evaluate_week4_market_replication.py
```

The historical-options endpoint requires an Alpha Vantage premium plan. When
access is unavailable, only this optional market-replication extension remains
blocked; the supervisor-approved Monte Carlo Week 4 evaluation is complete.
See `docs/week4_model_validation_report.md` and `docs/week4_weekly_report.md`.

## Week 3 BSM chooser model

The reusable model reproduces the paper's seeded two-period BSM simulation:

```bash
python scripts/chooser_bsm.py
```

The result is saved to `week 3 results/chooser_bsm_results.json`.

Week 3 deliverables:

- `notebooks/week3_bsm_chooser_model.ipynb`
- `notebooks/week3_validation.ipynb`
- `config/week3_bsm_chooser.json`
- `docs/week3_model_notes.md`

At the choice date, it compares the simulated stock price with the strike to
select the call or put, matching the paper.

## Week 2 data policy

- The dataset starts on 2018-01-01 and ends on the Friday of the latest fully completed week.
- A Friday becomes eligible after 18:00 America/New_York, allowing upstream daily data to settle.
- The downloader prefers efinance and automatically falls back to Yahoo Finance when efinance is unavailable.
- Nominal JPM prices preserve the spot used by option-pricing models; corporate-action-adjusted prices drive returns, momentum, and realized-volatility features.
- JPM trading dates are the master calendar.
- Treasury and VIX values are forward-filled for at most five trading days; future data is never backfilled.
- JPM news sentiment comes from Alpha Vantage's ticker-level sentiment score.
- News published at or after 16:00 America/New_York is assigned to the next JPM trading day.
- GitHub Actions restores the previous successful raw-data artifact and fetches only the newest news week, keeping the weekly run within the free Alpha Vantage request budget.
- `jpm_sentiment_available` identifies dates covered by the news API; uncovered historical gaps are never presented as genuine no-news observations.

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

- `data/processed/chooser_features_full.csv`
- `data/processed/chooser_features_model_ready.csv`
- `data/processed/data_quality_report.json`

The processing parameters are in `config/preprocessing.json`; feature definitions are in `docs/feature_dictionary.md`.

## Automation

`.github/workflows/data_pipeline.yml` runs every Monday at 06:00 UTC and can also be started manually. Each run rebuilds the full dataset through the previous completed Friday. Add `FRED_API_KEY` and `ALPHA_VANTAGE_API_KEY` as GitHub Actions secrets. Generated datasets are uploaded as the `chooser-option-weekly-dataset` artifact rather than committed to the repository.

For a reproducible historical rerun, override the dynamic end date before running both scripts:

```powershell
$env:DATA_END_DATE="2024-12-31"
python scripts/pull_raw_data.py
python scripts/preprocess_data.py
```
