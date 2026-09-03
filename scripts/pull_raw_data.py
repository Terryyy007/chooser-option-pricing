from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import efinance as ef

try:
    from scripts.date_utils import resolve_data_end_date, resolve_data_start_date
except ModuleNotFoundError:
    from date_utils import resolve_data_end_date, resolve_data_start_date


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# 项目根目录与常用路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# 数据下载参数
SYMBOL = "JPM"
START_DATE = resolve_data_start_date("2018-01-01").isoformat()
END_DATE = resolve_data_end_date().isoformat()
if START_DATE > END_DATE:
    raise ValueError(f"START_DATE {START_DATE} is after END_DATE {END_DATE}")

# FRED 数据代码与保存列名的对应关系
FRED_SERIES = {
    "DGS3MO": "treasury_3m",
    "DGS1": "treasury_1y",
    "DGS10": "treasury_10y",
    "VIXCLS": "vix_close",
}
ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/JPM"
PRICE_SOURCE_USED = None


def load_env(path: Path = ENV_PATH) -> None:
    """读取 .env 文件中的 API key 等环境变量。"""
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """保存 DataFrame 到 CSV，并自动创建文件夹。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows -> {path.relative_to(PROJECT_ROOT)}")


def fetch_jpm_price_series_from_efinance(
    *, fqt: int, output_filename: str, description: str
) -> None:
    """Download one JPM price series from efinance."""
    print(f"Downloading {SYMBOL} {description} prices from efinance...")
    history = pd.DataFrame()
    last_error = None
    for attempt in range(1, 5):
        try:
            history = ef.stock.get_quote_history(
                "106.JPM",
                beg=START_DATE.replace("-", ""),
                end=END_DATE.replace("-", ""),
                klt=101,
                fqt=fqt,
                quote_id_mode=True,
                use_id_cache=False,
            )
            if not history.empty:
                break
        except Exception as exc:
            last_error = exc
        if attempt < 4:
            delay = attempt * 5
            print(f"efinance attempt {attempt} failed; retrying in {delay}s...")
            time.sleep(delay)

    if history.empty:
        detail = f": {last_error}" if last_error else ""
        raise RuntimeError(
            f"efinance returned no {description} data for {SYMBOL}{detail}"
        )

    column_map = {
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "turnover",
    }
    missing = [column for column in column_map if column not in history.columns]
    if missing:
        raise RuntimeError(f"efinance response is missing columns: {missing}")

    prices = history[list(column_map)].rename(columns=column_map)
    prices["date"] = pd.to_datetime(prices["date"]).dt.date
    prices = prices.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    save_csv(prices, RAW_DATA_DIR / output_filename)


def fetch_jpm_prices_from_efinance() -> None:
    """Download both nominal and forward-adjusted JPM daily prices."""
    fetch_jpm_price_series_from_efinance(
        fqt=0,
        output_filename="jpm_prices.csv",
        description="unadjusted",
    )
    fetch_jpm_price_series_from_efinance(
        fqt=1,
        output_filename="jpm_prices_adjusted.csv",
        description="forward-adjusted",
    )


def fetch_jpm_prices_from_yahoo() -> None:
    """Fallback price download using Yahoo's chart response."""
    start = pd.Timestamp(START_DATE, tz="UTC")
    end_exclusive = pd.Timestamp(END_DATE, tz="UTC") + pd.Timedelta(days=1)
    response = requests.get(
        YAHOO_CHART_URL,
        params={
            "period1": int(start.timestamp()),
            "period2": int(end_exclusive.timestamp()),
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(f"Yahoo Finance HTTP status {response.status_code}")
    chart = response.json().get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance chart error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError("Yahoo Finance returned no JPM chart result")

    result = results[0]
    timestamps = result.get("timestamp", [])
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    adjusted_values = (
        result.get("indicators", {}).get("adjclose") or [{}]
    )[0].get("adjclose", [])
    if not timestamps or len(adjusted_values) != len(timestamps):
        raise RuntimeError("Yahoo Finance returned incomplete adjusted-price data")

    dates = pd.to_datetime(pd.Series(timestamps), unit="s", utc=True).dt.tz_convert(
        "America/New_York"
    ).dt.date
    prices = pd.DataFrame(
        {
            "date": dates,
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
    )
    for column in ["open", "high", "low", "close", "volume"]:
        prices[column] = pd.to_numeric(prices[column], errors="coerce")
    prices = prices.dropna(subset=["open", "high", "low", "close", "volume"])
    prices = prices.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    adjusted_close = pd.to_numeric(pd.Series(adjusted_values), errors="coerce")
    adjustment = adjusted_close / pd.to_numeric(quote.get("close"), errors="coerce")
    adjusted = prices.copy()
    factor_by_date = pd.DataFrame({"date": dates, "factor": adjustment}).dropna()
    adjusted = adjusted.merge(factor_by_date, on="date", how="left", validate="one_to_one")
    if adjusted["factor"].isna().any():
        raise RuntimeError("Yahoo Finance adjustment factors do not cover all price rows")
    for column in ["open", "high", "low", "close"]:
        adjusted[column] = adjusted[column] * adjusted["factor"]
    adjusted = adjusted.drop(columns="factor")

    save_csv(prices, RAW_DATA_DIR / "jpm_prices.csv")
    save_csv(adjusted, RAW_DATA_DIR / "jpm_prices_adjusted.csv")


def fetch_jpm_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use efinance first and automatically fall back to Yahoo Finance."""
    global PRICE_SOURCE_USED
    try:
        fetch_jpm_prices_from_efinance()
        PRICE_SOURCE_USED = "efinance"
    except Exception as exc:
        print(
            f"efinance price download failed ({type(exc).__name__}); "
            "trying Yahoo Finance fallback..."
        )
        fetch_jpm_prices_from_yahoo()
        PRICE_SOURCE_USED = "Yahoo Finance chart fallback"

    return (
        pd.read_csv(RAW_DATA_DIR / "jpm_prices.csv"),
        pd.read_csv(RAW_DATA_DIR / "jpm_prices_adjusted.csv"),
    )


def fetch_jpm_dividends_from_alpha_vantage() -> pd.DataFrame:
    """Download JPM cash-dividend history from Alpha Vantage."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        raise RuntimeError("ALPHA_VANTAGE_API_KEY is missing.")

    response = requests.get(
        ALPHA_VANTAGE_URL,
        params={"function": "DIVIDENDS", "symbol": SYMBOL, "apikey": api_key},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    error = payload.get("Error Message") or payload.get("Information") or payload.get("Note")
    if error:
        raise RuntimeError(f"Alpha Vantage API: {error}")
    rows = payload.get("data", [])
    if not rows:
        raise RuntimeError("Alpha Vantage returned no JPM dividend data.")

    dividends = pd.DataFrame(rows)
    dividends = dividends.rename(
        columns={"ex_dividend_date": "date", "amount": "dividend"}
    )[["date", "dividend"]]
    dividends["date"] = pd.to_datetime(dividends["date"], errors="coerce")
    dividends["dividend"] = pd.to_numeric(dividends["dividend"], errors="coerce")
    start = pd.Timestamp(START_DATE)
    end = pd.Timestamp(END_DATE)
    return dividends.loc[
        dividends["date"].between(start, end) & dividends["dividend"].notna()
    ].sort_values("date").assign(date=lambda x: x["date"].dt.date)


def fetch_jpm_dividends() -> None:
    """Download JPM dividends directly from Alpha Vantage."""
    print(f"Downloading {SYMBOL} dividends from Alpha Vantage...")
    dividends = fetch_jpm_dividends_from_alpha_vantage()
    save_csv(dividends, RAW_DATA_DIR / "jpm_dividends.csv")


def fetch_jpm_news_sentiment_from_alpha_vantage() -> tuple[pd.DataFrame, dict]:
    """Fetch the latest week and merge it with the previous news cache."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        raise RuntimeError("ALPHA_VANTAGE_API_KEY is missing.")

    start = pd.Timestamp(START_DATE)
    end = pd.Timestamp(END_DATE)
    window_start = max(start, end - pd.Timedelta(days=6))
    print(f"  News window {window_start.date()} to {end.date()}...")
    request_params = {
        "function": "NEWS_SENTIMENT",
        "tickers": SYMBOL,
        "time_from": window_start.strftime("%Y%m%dT0000"),
        "time_to": end.strftime("%Y%m%dT2359"),
        "sort": "EARLIEST",
        "limit": 1000,
        "apikey": api_key,
    }
    response = None
    payload = None
    # The free Alpha Vantage tier enforces a per-second burst limit. Dividends
    # are requested immediately before news in the full pipeline, so leave a
    # small gap and retry only explicit throttling responses.
    time.sleep(1.2)
    for attempt in range(1, 5):
        try:
            response = requests.get(
                ALPHA_VANTAGE_URL, params=request_params, timeout=60
            )
        except requests.RequestException as exc:
            if attempt == 4:
                raise RuntimeError(
                    "Alpha Vantage NEWS_SENTIMENT connection failed after "
                    f"4 attempts ({type(exc).__name__})"
                ) from None
            delay = attempt * 5
            print(f"    Connection attempt {attempt} failed; retrying in {delay}s...")
            time.sleep(delay)
            continue
        if response.ok:
            payload = response.json()
            throttle_message = (
                payload.get("Information") or payload.get("Note") or ""
            )
            if "sparingly" in str(throttle_message).lower() and attempt < 4:
                delay = attempt * 2
                print(f"    API rate limit reached; retrying in {delay}s...")
                time.sleep(delay)
                continue
        break
    if response is None:
        raise RuntimeError("Alpha Vantage NEWS_SENTIMENT returned no response")
    if not response.ok:
        raise RuntimeError(
            f"Alpha Vantage NEWS_SENTIMENT HTTP status {response.status_code}"
        )
    payload = payload if payload is not None else response.json()
    error = (
        payload.get("Error Message")
        or payload.get("Information")
        or payload.get("Note")
    )
    if error:
        safe_error = str(error).replace(api_key, "<redacted>")
        raise RuntimeError(f"Alpha Vantage NEWS_SENTIMENT API: {safe_error}")

    feed = payload.get("feed", [])
    articles = []
    for article in feed:
        ticker_entry = next(
            (
                item
                for item in article.get("ticker_sentiment", [])
                if item.get("ticker") == SYMBOL
            ),
            None,
        )
        if ticker_entry is None:
            continue
        articles.append(
            {
                "published_at_utc": article.get("time_published"),
                "title": article.get("title"),
                "summary": article.get("summary"),
                "source": article.get("source"),
                "url": article.get("url"),
                "overall_sentiment_score": article.get("overall_sentiment_score"),
                "overall_sentiment_label": article.get("overall_sentiment_label"),
                "jpm_relevance_score": ticker_entry.get("relevance_score"),
                "jpm_sentiment_score_signed": ticker_entry.get(
                    "ticker_sentiment_score"
                ),
                "jpm_sentiment_label": ticker_entry.get("ticker_sentiment_label"),
            }
        )

    cache_path = RAW_DATA_DIR / "jpm_news_sentiment.csv"
    legacy_path = RAW_DATA_DIR / "jpm_news_sentiment_2018_2024.csv"
    cached_news = pd.DataFrame()
    used_legacy_cache = False
    if cache_path.exists():
        cached_news = pd.read_csv(cache_path)
    elif legacy_path.exists():
        cached_news = pd.read_csv(legacy_path)
        used_legacy_cache = True

    frames = [frame for frame in [cached_news, pd.DataFrame(articles)] if not frame.empty]
    if not frames:
        raise RuntimeError(
            "No previous JPM news cache exists and the latest weekly request was empty."
        )
    news = pd.concat(frames, ignore_index=True)
    news["published_at_utc"] = pd.to_datetime(
        news["published_at_utc"], format="mixed", errors="coerce", utc=True
    )
    for column in [
        "overall_sentiment_score",
        "jpm_relevance_score",
        "jpm_sentiment_score_signed",
    ]:
        news[column] = pd.to_numeric(news[column], errors="coerce")
    news = news.dropna(
        subset=[
            "published_at_utc",
            "jpm_relevance_score",
            "jpm_sentiment_score_signed",
        ]
    )
    news = news.loc[
        news["jpm_relevance_score"].between(0, 1)
        & news["jpm_sentiment_score_signed"].between(-1, 1)
    ].copy()
    news = news.drop_duplicates(subset=["url"], keep="first")
    news = news.drop_duplicates(
        subset=["published_at_utc", "title"], keep="first"
    ).sort_values("published_at_utc").reset_index(drop=True)

    coverage_path = RAW_DATA_DIR / "jpm_news_coverage.json"
    if coverage_path.exists():
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        intervals = coverage.get("intervals", [])
    elif used_legacy_cache:
        intervals = [{"start": START_DATE, "end": "2024-12-31"}]
    else:
        intervals = []
    intervals.append(
        {"start": window_start.date().isoformat(), "end": end.date().isoformat()}
    )
    coverage = {
        "intervals": merge_date_intervals(intervals),
        "latest_request": {
            "start": window_start.date().isoformat(),
            "end": end.date().isoformat(),
            "articles_returned": len(feed),
            "response_capped_at_1000": len(feed) >= 1000,
        },
    }
    return news, coverage


def merge_date_intervals(intervals: list[dict]) -> list[dict]:
    normalized = sorted(
        (pd.Timestamp(item["start"]), pd.Timestamp(item["end"]))
        for item in intervals
    )
    merged: list[list[pd.Timestamp]] = []
    for interval_start, interval_end in normalized:
        if not merged or interval_start > merged[-1][1] + pd.Timedelta(days=1):
            merged.append([interval_start, interval_end])
        else:
            merged[-1][1] = max(merged[-1][1], interval_end)
    return [
        {"start": item[0].date().isoformat(), "end": item[1].date().isoformat()}
        for item in merged
    ]


def fetch_jpm_news_sentiment() -> None:
    """Increment the cached JPM news with Alpha Vantage's latest weekly scores."""
    print(f"Downloading {SYMBOL} news sentiment from Alpha Vantage...")
    news, coverage = fetch_jpm_news_sentiment_from_alpha_vantage()
    save_csv(news, RAW_DATA_DIR / "jpm_news_sentiment.csv")
    coverage_path = RAW_DATA_DIR / "jpm_news_coverage.json"
    coverage_path.write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    print(f"Saved news coverage -> {coverage_path.relative_to(PROJECT_ROOT)}")


def fetch_fred_series(series_id: str, column_name: str) -> pd.DataFrame:
    """从 FRED 下载单个时间序列，并转换成标准 DataFrame。"""
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY is missing. Add it to the .env file first.")

    response = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": START_DATE,
            "observation_end": END_DATE,
        },
        timeout=30,
    )
    response.raise_for_status()

    payload = response.json()
    if "observations" not in payload:
        raise RuntimeError(f"Unexpected FRED response for {series_id}: {payload}")

    data = pd.DataFrame(payload["observations"])
    data = data[["date", "value"]].rename(columns={"value": column_name})

    # FRED 缺失值通常用 "." 表示，这里转成真正的缺失值
    data[column_name] = pd.to_numeric(data[column_name].replace(".", pd.NA), errors="coerce")
    return data


def fetch_fred_data() -> None:
    """下载 Treasury rates 和 VIX，并分别保存成 CSV。"""
    print("Downloading Treasury rates and VIX from FRED...")
    series_data = {
        series_id: fetch_fred_series(series_id, column_name)
        for series_id, column_name in FRED_SERIES.items()
    }

    # 合并 3M、1Y、10Y 国债利率
    treasury = series_data["DGS3MO"]
    for series_id in ["DGS1", "DGS10"]:
        treasury = treasury.merge(series_data[series_id], on="date", how="outer")
    treasury = treasury.sort_values("date")
    save_csv(treasury, RAW_DATA_DIR / "treasury_rates.csv")

    # 保存 VIX 数据
    vix = series_data["VIXCLS"].sort_values("date")
    save_csv(vix, RAW_DATA_DIR / "vix.csv")


def save_data_window_manifest() -> None:
    manifest = {
        "start_date": START_DATE,
        "end_date": END_DATE,
        "end_date_policy": "latest completed trading weekday after 18:00 America/New_York",
        "price_source": PRICE_SOURCE_USED,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path = RAW_DATA_DIR / "data_window.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved data window -> {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    """主程序：依次下载 JPM 数据和 FRED 数据。"""
    load_env()
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    failures = []

    # 即使一个数据源失败，也继续尝试其他数据源
    for fetch_func in [
        fetch_jpm_prices,
        fetch_jpm_dividends,
        fetch_jpm_news_sentiment,
        fetch_fred_data,
    ]:
        try:
            fetch_func()
        except Exception as exc:
            failures.append(f"{fetch_func.__name__}: {exc}")
            print(f"\nFAILED: {exc}")

    if failures:
        print("\nSome raw data pulls failed:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)

    save_data_window_manifest()
    print(f"\nRaw data pull complete for {START_DATE} through {END_DATE}.")
    print("Next step: inspect missing values and date alignment in a notebook.")


if __name__ == "__main__":
    main()
