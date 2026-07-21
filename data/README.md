# Data Directory

Generated datasets will be stored here.

- `raw/`: untouched API outputs from efinance, Alpha Vantage, and FRED.
- `raw/jpm_news_sentiment_2018_2024.csv`: article-level JPM relevance and sentiment returned by Alpha Vantage.
- `processed/chooser_features_full_2018_2024.csv`: aligned data including expected rolling-window warm-up gaps.
- `processed/chooser_features_model_ready_2018_2024.csv`: complete Week 2 feature matrix with warm-up rows removed.
- `processed/data_quality_report.json`: automated validation summary and feature inventory.

The `raw/` and `processed/` folders are ignored by Git because they may contain large or frequently changing files.
