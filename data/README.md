# Data Directory

Generated datasets will be stored here.

- `raw/`: untouched API outputs from efinance, Alpha Vantage, and FRED.
- `raw/data_window.json`: the dynamic weekly data boundary used by the latest pull.
- `raw/jpm_news_sentiment.csv`: article-level JPM relevance and sentiment returned by Alpha Vantage.
- `raw/jpm_news_coverage.json`: intervals for which Alpha Vantage news was actually requested.
- `processed/chooser_features_full.csv`: aligned data including expected rolling-window warm-up gaps.
- `processed/chooser_features_model_ready.csv`: complete feature matrix with warm-up rows removed.
- `processed/data_quality_report.json`: automated validation summary and feature inventory.

The `raw/` and `processed/` folders are ignored by Git because they may contain large or frequently changing files.
