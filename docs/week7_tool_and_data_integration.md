# Week 7 Streamlit Tool and Real-Data Integration

## Scope

Week 7 Parts 2 and 3 add a Streamlit pricing interface and a daily latest-completed-market-data workflow. The app reuses the Week 6 selected Route 1 model and the existing Week 1-2 download/preprocessing pipeline; daily refreshes update inputs but do not retrain the model.

## Streamlit pricing prototype

Start the app from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Or without activation:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The interface provides:

1. A fixed rolling paper contract: strike `150`, choice time `0.5` years, and maturity `1.0` year.
2. Spot, 1-year Treasury rate, dividend yield, and all 24 Route 1 features from the same latest complete valuation row.
3. An opt-in manual override for the three market inputs; an overridden result is labelled as a scenario quote.
4. The Week 6 Route 1 predicted 20-day volatility and resulting BSM simple-chooser price.
5. The valuation date, actual source, latest-market snapshot, refresh status, sensitivity ranking, and historical worst-case results.

At the first app run for each target market date, the app attempts one automatic refresh. The target is the current New York weekday after 18:00; before 18:00 it is the prior weekday, and weekends roll back to Friday. Holidays and upstream publication delays naturally fall back because the actual valuation date is the newest complete processed row. A failed refresh leaves the last usable processed or modeling data available and produces a visible warning.

To explicitly select and record the cached modeling dataset without any API request:

```powershell
.\.venv\Scripts\python.exe scripts\refresh_week7_data.py --use-cached
```

## Real-data refresh

The manual integration entry point is:

```powershell
.\.venv\Scripts\python.exe scripts\refresh_week7_data.py
```

It executes:

1. `scripts/pull_raw_data.py`
2. `scripts/preprocess_data.py`

The first step downloads JPM nominal and adjusted prices, dividends, news sentiment, Treasury rates, and VIX through the target date. The second aligns the sources and rebuilds the 24 Route 1 features. The app selects the newest row complete for every Route 1 feature and spot; that same row supplies spot, Treasury rate, and dividend yield. The manual command and UI Refresh button bypass the once-per-target-date automatic-attempt limit.

To rebuild features from already-downloaded raw files without calling APIs:

```powershell
.\.venv\Scripts\python.exe scripts\refresh_week7_data.py --skip-download
```

## API configuration

The downloader reads `.env`, not `.env.example`. `.env` is ignored by Git. Before live refresh, both values must be real keys:

```dotenv
FRED_API_KEY=...
ALPHA_VANTAGE_API_KEY=...
```

The refresh wrapper validates configuration before starting downloads. It never changes either Key. If a Key is missing or still a placeholder, it records a clear failure and sends no requests.

## Refresh status

Every run atomically writes `week 7 results/data_refresh_status.json`, including:

- `running`, `success`, or `failed` status;
- UTC start and finish times;
- target market date, actual valuation date, attempt time, and refresh mode;
- requested and completed scripts;
- return codes and the final 4,000 characters of each log;
- latest processed date and dataset path after success;
- a concise error after failure.

Atomic replacement prevents Streamlit from reading a partially written JSON file. Subprocess isolation also ensures the dynamic data end date is recalculated on every refresh.

## Operational limitations

1. This is a latest-completed-daily-data workflow, not a streaming or intraday market-data feed.
2. Treasury, VIX, dividend, or news releases can lag the target date; the displayed valuation date is authoritative.
3. Free Alpha Vantage limits can restrict historical news coverage.
4. The final Route 1 model is not retrained during refresh; it scores the new feature row with the Week 6 fitted model.
5. The dashboard is a research prototype and not a production quote or trading service.
