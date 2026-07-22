from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from scripts.date_utils import resolve_data_end_date, resolve_data_start_date
except ModuleNotFoundError:
    from date_utils import resolve_data_end_date, resolve_data_start_date


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "preprocessing.json"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
NEWS_COVERAGE_FILENAME = "jpm_news_coverage.json"

RAW_FILES = {
    "prices": "jpm_prices.csv",
    "adjusted_prices": "jpm_prices_adjusted.csv",
    "dividends": "jpm_dividends.csv",
    "news": "jpm_news_sentiment.csv",
    "treasury": "treasury_rates.csv",
    "vix": "vix.csv",
}

BASE_REQUIRED_COLUMNS = {
    "prices": {"date", "open", "high", "low", "close", "volume"},
    "adjusted_prices": {"date", "open", "high", "low", "close"},
    "dividends": {"date", "dividend"},
    "news": {
        "published_at_utc",
        "title",
        "url",
        "jpm_relevance_score",
        "jpm_sentiment_score_signed",
    },
    "treasury": {"date", "treasury_3m", "treasury_1y", "treasury_10y"},
    "vix": {"date", "vix_close"},
}


class DataQualityError(ValueError):
    """Raised when an input or output dataset violates a required invariant."""


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = {
        "start_date",
        "end_date",
        "annualization_factor",
        "forward_fill_limit",
        "volatility_windows",
        "momentum_windows",
        "correlation_windows",
        "dividend_window",
        "minimum_feature_count",
    }
    missing = required.difference(config)
    if missing:
        raise DataQualityError(f"Config is missing keys: {sorted(missing)}")
    config["_resolved_start_date"] = resolve_data_start_date(
        config["start_date"]
    ).isoformat()
    config["_resolved_end_date"] = resolve_data_end_date(
        config["end_date"]
    ).isoformat()
    return config


def _read_csv(path: Path, dataset_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {dataset_name} input: {path}. Run scripts/pull_raw_data.py first."
        )
    data = pd.read_csv(path)
    missing = BASE_REQUIRED_COLUMNS[dataset_name].difference(data.columns)
    if missing:
        raise DataQualityError(
            f"{dataset_name} is missing required columns: {sorted(missing)}"
        )
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise DataQualityError(f"{dataset_name} contains invalid dates")
    if data["date"].duplicated().any():
        duplicated = data.loc[data["date"].duplicated(), "date"].dt.strftime("%Y-%m-%d")
        raise DataQualityError(
            f"{dataset_name} contains duplicate dates: {duplicated.head().tolist()}"
        )
    return data.sort_values("date").reset_index(drop=True)


def _convert_numeric(data: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    all_missing = [column for column in columns if data[column].isna().all()]
    if all_missing:
        raise DataQualityError(f"{name} has fully missing numeric columns: {all_missing}")


def _read_news_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing news input: {path}. Run scripts/pull_raw_data.py first."
        )
    news = pd.read_csv(path)
    missing = BASE_REQUIRED_COLUMNS["news"].difference(news.columns)
    if missing:
        raise DataQualityError(f"news is missing required columns: {sorted(missing)}")
    news["published_at_utc"] = pd.to_datetime(
        news["published_at_utc"], errors="coerce", utc=True
    )
    if news["published_at_utc"].isna().any():
        raise DataQualityError("news contains invalid publication timestamps")
    _convert_numeric(
        news,
        ["jpm_relevance_score", "jpm_sentiment_score_signed"],
        "news",
    )
    if not news["jpm_relevance_score"].between(0, 1).all():
        raise DataQualityError("news relevance scores must be between 0 and 1")
    if not news["jpm_sentiment_score_signed"].between(-1, 1).all():
        raise DataQualityError("signed news sentiment scores must be between -1 and 1")
    return news.sort_values("published_at_utc").reset_index(drop=True)


def _read_news_coverage(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing news coverage metadata: {path}. Run scripts/pull_raw_data.py first."
        )
    coverage = json.loads(path.read_text(encoding="utf-8"))
    intervals = coverage.get("intervals")
    if not isinstance(intervals, list):
        raise DataQualityError("news coverage metadata must contain an intervals list")
    for item in intervals:
        if "start" not in item or "end" not in item:
            raise DataQualityError("each news coverage interval needs start and end")
        if pd.Timestamp(item["start"]) > pd.Timestamp(item["end"]):
            raise DataQualityError(f"invalid news coverage interval: {item}")
    return coverage


def _read_data_window(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_raw_data(raw_dir: Path = DEFAULT_RAW_DIR) -> dict[str, pd.DataFrame]:
    datasets = {
        name: _read_csv(raw_dir / filename, name)
        for name, filename in RAW_FILES.items()
        if name != "news"
    }
    datasets["news"] = _read_news_csv(raw_dir / RAW_FILES["news"])
    datasets["news_coverage"] = _read_news_coverage(
        raw_dir / NEWS_COVERAGE_FILENAME
    )
    datasets["data_window"] = _read_data_window(raw_dir / "data_window.json")
    _convert_numeric(
        datasets["prices"],
        ["open", "high", "low", "close", "volume"],
        "prices",
    )
    _convert_numeric(
        datasets["adjusted_prices"],
        ["open", "high", "low", "close"],
        "adjusted_prices",
    )
    _convert_numeric(datasets["dividends"], ["dividend"], "dividends")
    _convert_numeric(
        datasets["treasury"],
        ["treasury_3m", "treasury_1y", "treasury_10y"],
        "treasury",
    )
    _convert_numeric(datasets["vix"], ["vix_close"], "vix")
    return datasets


def aggregate_news_to_trading_days(
    news: pd.DataFrame, trading_dates: pd.Series
) -> pd.DataFrame:
    """Map news to the first close at which it was publicly available."""
    trading_days = pd.DatetimeIndex(pd.to_datetime(trading_dates)).normalize()
    if trading_days.empty:
        raise DataQualityError("Cannot align news without trading dates")

    aligned = news.copy()
    local_time = aligned["published_at_utc"].dt.tz_convert("America/New_York")
    local_date = pd.DatetimeIndex(local_time.dt.tz_localize(None).dt.normalize())
    before_close = (local_time.dt.hour * 60 + local_time.dt.minute) < 16 * 60

    positions = trading_days.searchsorted(local_date, side="left")
    valid_position = positions < len(trading_days)
    is_trading_day = np.zeros(len(aligned), dtype=bool)
    is_trading_day[valid_position] = (
        trading_days[positions[valid_position]] == local_date[valid_position]
    )
    positions = positions + (is_trading_day & ~before_close.to_numpy()).astype(int)
    within_range = positions < len(trading_days)
    aligned = aligned.loc[within_range].copy()
    aligned["date"] = trading_days[positions[within_range]].to_numpy()

    aligned["weighted_sentiment"] = (
        aligned["jpm_sentiment_score_signed"] * aligned["jpm_relevance_score"]
    )
    grouped = aligned.groupby("date", as_index=False).agg(
        jpm_news_count=("jpm_sentiment_score_signed", "size"),
        jpm_news_relevance_sum=("jpm_relevance_score", "sum"),
        weighted_sentiment_sum=("weighted_sentiment", "sum"),
        unweighted_sentiment=("jpm_sentiment_score_signed", "mean"),
    )
    grouped["jpm_sentiment_signed"] = np.where(
        grouped["jpm_news_relevance_sum"] > 0,
        grouped["weighted_sentiment_sum"] / grouped["jpm_news_relevance_sum"],
        grouped["unweighted_sentiment"],
    )
    grouped["jpm_sentiment_score"] = (
        grouped["jpm_sentiment_signed"].clip(-1, 1) + 1
    ) / 2
    grouped["jpm_has_news"] = 1
    return grouped[
        [
            "date",
            "jpm_sentiment_score",
            "jpm_sentiment_signed",
            "jpm_news_count",
            "jpm_has_news",
            "jpm_news_relevance_sum",
        ]
    ]


def validate_raw_prices(prices: pd.DataFrame, name: str) -> None:
    required_price_columns = ["open", "high", "low", "close"]
    if prices[required_price_columns].isna().any().any():
        raise DataQualityError(f"{name} contains missing OHLC values")
    if (prices[required_price_columns] <= 0).any().any():
        raise DataQualityError(f"{name} contains non-positive OHLC values")
    invalid_high = prices["high"] < prices[["open", "close", "low"]].max(axis=1)
    invalid_low = prices["low"] > prices[["open", "close", "high"]].min(axis=1)
    if invalid_high.any() or invalid_low.any():
        raise DataQualityError(f"{name} contains inconsistent OHLC rows")


def align_and_clean(datasets: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    prices = datasets["prices"].copy()
    adjusted = datasets["adjusted_prices"].copy()
    validate_raw_prices(prices, "prices")
    validate_raw_prices(adjusted, "adjusted_prices")

    start = pd.Timestamp(config["_resolved_start_date"])
    end = pd.Timestamp(config["_resolved_end_date"])
    if start > end:
        raise DataQualityError(f"Configured start date {start.date()} is after {end.date()}")
    prices = prices.loc[prices["date"].between(start, end)].copy()
    adjusted = adjusted.loc[adjusted["date"].between(start, end)].copy()
    if prices.empty:
        raise DataQualityError("No nominal price rows fall inside the configured date range")

    prices = prices.rename(
        columns={
            "open": "raw_open",
            "high": "raw_high",
            "low": "raw_low",
            "close": "raw_close",
            "volume": "raw_volume",
            "turnover": "raw_turnover",
        }
    )
    adjusted = adjusted[["date", "open", "high", "low", "close"]].rename(
        columns={
            "open": "adjusted_open",
            "high": "adjusted_high",
            "low": "adjusted_low",
            "close": "adjusted_close",
        }
    )
    data = prices.merge(adjusted, on="date", how="left", validate="one_to_one")
    adjusted_columns = [
        "adjusted_open",
        "adjusted_high",
        "adjusted_low",
        "adjusted_close",
    ]
    if data[adjusted_columns].isna().any().any():
        missing_dates = data.loc[
            data[adjusted_columns].isna().any(axis=1), "date"
        ].dt.strftime("%Y-%m-%d")
        raise DataQualityError(
            "Adjusted prices do not cover every nominal-price trading day: "
            f"{missing_dates.head().tolist()}"
        )

    treasury = datasets["treasury"]
    vix = datasets["vix"]
    dividends = (
        datasets["dividends"]
        .groupby("date", as_index=False, sort=True)["dividend"]
        .sum()
    )
    data = data.merge(treasury, on="date", how="left", validate="one_to_one")
    data = data.merge(vix, on="date", how="left", validate="one_to_one")
    data = data.merge(dividends, on="date", how="left", validate="one_to_one")
    daily_news = aggregate_news_to_trading_days(datasets["news"], data["date"])
    data = data.merge(daily_news, on="date", how="left", validate="one_to_one")
    sentiment_available = pd.Series(False, index=data.index)
    for interval in datasets["news_coverage"]["intervals"]:
        sentiment_available |= data["date"].between(
            pd.Timestamp(interval["start"]), pd.Timestamp(interval["end"])
        )
    data["jpm_sentiment_available"] = sentiment_available.astype(int)

    fill_limit = int(config["forward_fill_limit"])
    market_columns = ["treasury_3m", "treasury_1y", "treasury_10y", "vix_close"]
    # Forward fill uses only information already observed; never backfill from the future.
    data[market_columns] = data[market_columns].ffill(limit=fill_limit)
    data["dividend"] = data["dividend"].fillna(0.0)
    data["jpm_sentiment_score"] = data["jpm_sentiment_score"].fillna(0.5)
    data["jpm_sentiment_signed"] = data["jpm_sentiment_signed"].fillna(0.0)
    data["jpm_news_count"] = data["jpm_news_count"].fillna(0).astype(int)
    data["jpm_has_news"] = data["jpm_has_news"].fillna(0).astype(int)
    data["jpm_news_relevance_sum"] = data["jpm_news_relevance_sum"].fillna(0.0)
    data["date"] = pd.to_datetime(data["date"])
    return data.sort_values("date").reset_index(drop=True)


def add_features(data: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[str]]:
    result = data.copy()
    annualization = int(config["annualization_factor"])

    result["daily_return"] = result["adjusted_close"].pct_change(fill_method=None)
    result["log_return"] = np.log(
        result["adjusted_close"] / result["adjusted_close"].shift(1)
    )
    result["volume_change"] = result["raw_volume"].pct_change(fill_method=None)

    feature_columns = ["daily_return", "log_return", "volume_change"]

    for window in config["momentum_windows"]:
        column = f"price_momentum_{window}d"
        result[column] = result["adjusted_close"].pct_change(
            periods=int(window), fill_method=None
        )
        feature_columns.append(column)

    for window in config["volatility_windows"]:
        column = f"realized_vol_{window}d"
        result[column] = (
            result["log_return"].rolling(int(window)).std(ddof=1)
            * math.sqrt(annualization)
        )
        feature_columns.append(column)

    volume_window = 20
    volume_mean = result["raw_volume"].rolling(volume_window).mean()
    volume_std = result["raw_volume"].rolling(volume_window).std(ddof=1)
    result["volume_zscore_20d"] = (result["raw_volume"] - volume_mean) / volume_std
    feature_columns.append("volume_zscore_20d")

    result["vix_change_5d"] = result["vix_close"].pct_change(
        periods=5, fill_method=None
    )
    result["vix_daily_change"] = result["vix_close"].pct_change(fill_method=None)
    feature_columns.extend(["vix_close", "vix_change_5d"])

    for window in config["correlation_windows"]:
        column = f"jpm_vix_corr_{window}d"
        result[column] = result["daily_return"].rolling(int(window)).corr(
            result["vix_daily_change"]
        )
        feature_columns.append(column)

    result["term_spread_10y_3m"] = result["treasury_10y"] - result["treasury_3m"]
    result["rate_momentum_5d"] = result["treasury_10y"].diff(5)
    feature_columns.extend(
        [
            "treasury_3m",
            "treasury_1y",
            "treasury_10y",
            "term_spread_10y_3m",
            "rate_momentum_5d",
        ]
    )

    dividend_window = int(config["dividend_window"])
    result["dividend_ttm"] = result["dividend"].rolling(
        dividend_window, min_periods=1
    ).sum()
    result["dividend_yield_ttm"] = result["dividend_ttm"] / result["raw_close"]
    feature_columns.extend(["dividend_ttm", "dividend_yield_ttm"])

    feature_columns.extend(
        [
            "jpm_sentiment_score",
            "jpm_news_count",
            "jpm_has_news",
            "jpm_sentiment_available",
        ]
    )

    result["return_outlier_flag"] = iqr_outlier_flag(result["daily_return"])
    result["volume_outlier_flag"] = iqr_outlier_flag(result["volume_change"])
    return result, feature_columns


def iqr_outlier_flag(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return pd.Series(False, index=series.index)
    q1, q3 = valid.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return ((series < lower) | (series > upper)).fillna(False)


def validate_processed(
    full_data: pd.DataFrame, model_ready: pd.DataFrame, feature_columns: list[str], config: dict
) -> dict:
    if len(feature_columns) < int(config["minimum_feature_count"]):
        raise DataQualityError(
            f"Only {len(feature_columns)} features were created; "
            f"minimum is {config['minimum_feature_count']}"
        )
    if full_data["date"].duplicated().any():
        raise DataQualityError("Processed data contains duplicate dates")
    if not full_data["date"].is_monotonic_increasing:
        raise DataQualityError("Processed data is not sorted by date")
    numeric = model_ready.select_dtypes(include=["number"])
    if np.isinf(numeric.to_numpy()).any():
        raise DataQualityError("Model-ready data contains infinite values")
    missing_features = model_ready[feature_columns].isna().sum()
    if (missing_features > 0).any():
        raise DataQualityError(
            f"Model-ready features contain missing values: "
            f"{missing_features[missing_features > 0].to_dict()}"
        )
    if model_ready.empty:
        raise DataQualityError("No model-ready rows remain after warm-up removal")
    requested_end = pd.Timestamp(config["_resolved_end_date"])
    actual_end = full_data["date"].max()
    stale_days = int((requested_end - actual_end).days)
    if stale_days > 7:
        raise DataQualityError(
            f"Price data ends on {actual_end.date()}, more than 7 days before "
            f"the requested weekly boundary {requested_end.date()}"
        )

    return {
        "status": "passed",
        "date_range": {
            "start": full_data["date"].min().strftime("%Y-%m-%d"),
            "end": full_data["date"].max().strftime("%Y-%m-%d"),
        },
        "requested_data_window": {
            "start": config["_resolved_start_date"],
            "end": config["_resolved_end_date"],
            "end_date_policy": config["end_date"],
        },
        "actual_end_date_staleness_days": max(stale_days, 0),
        "rows": {
            "aligned": int(len(full_data)),
            "model_ready": int(len(model_ready)),
            "warmup_or_missing_rows_removed": int(len(full_data) - len(model_ready)),
        },
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "remaining_missing_values": {
            column: int(count)
            for column, count in full_data.isna().sum().items()
            if count
        },
        "outliers_flagged": {
            "return": int(full_data["return_outlier_flag"].sum()),
            "volume": int(full_data["volume_outlier_flag"].sum()),
        },
        "price_policy": {
            "source": config.get("_price_source", "not recorded"),
            "option_spot": "nominal raw_close",
            "return_volatility_momentum": "corporate-action-adjusted close",
        },
        "sentiment_included": True,
        "sentiment": {
            "source": "Alpha Vantage NEWS_SENTIMENT",
            "days_with_news": int((full_data["jpm_has_news"] == 1).sum()),
            "articles_mapped": int(full_data["jpm_news_count"].sum()),
            "score_range": [
                float(full_data["jpm_sentiment_score"].min()),
                float(full_data["jpm_sentiment_score"].max()),
            ],
            "no_news_policy": "score=0.5, count=0, has_news=0",
            "coverage_intervals": config.get("_news_coverage_intervals", []),
            "unavailable_trading_days": int(
                (full_data["jpm_sentiment_available"] == 0).sum()
            ),
            "latest_response_capped_at_1000": bool(
                config.get("_news_latest_response_capped", False)
            ),
        },
    }


def run_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict:
    config = load_config(config_path)
    datasets = load_raw_data(raw_dir)
    config["_news_coverage_intervals"] = datasets["news_coverage"]["intervals"]
    config["_news_latest_response_capped"] = datasets["news_coverage"].get(
        "latest_request", {}
    ).get("response_capped_at_1000", False)
    config["_price_source"] = datasets["data_window"].get(
        "price_source", "not recorded"
    )
    cleaned = align_and_clean(datasets, config)
    featured, feature_columns = add_features(cleaned, config)

    required_model_columns = list(dict.fromkeys(feature_columns))
    model_ready = featured.dropna(subset=required_model_columns).copy()
    report = validate_processed(featured, model_ready, feature_columns, config)

    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / "chooser_features_full.csv"
    model_path = output_dir / "chooser_features_model_ready.csv"
    report_path = output_dir / "data_quality_report.json"
    featured.to_csv(full_path, index=False, date_format="%Y-%m-%d")
    model_ready.to_csv(model_path, index=False, date_format="%Y-%m-%d")
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(f"Saved {len(featured):,} aligned rows -> {full_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved {len(model_ready):,} model-ready rows -> {model_path.relative_to(PROJECT_ROOT)}")
    print(f"Created {len(feature_columns)} features; quality checks passed.")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Week 2 chooser-option dataset")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.raw_dir, args.output_dir, args.config)


if __name__ == "__main__":
    main()
