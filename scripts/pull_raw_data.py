from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import efinance as ef


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# 项目根目录与常用路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# 数据下载参数
SYMBOL = "JPM"
START_DATE = "2018-01-01"
END_DATE = "2024-12-31"

# FRED 数据代码与保存列名的对应关系
FRED_SERIES = {
    "DGS3MO": "treasury_3m",
    "DGS1": "treasury_1y",
    "DGS10": "treasury_10y",
    "VIXCLS": "vix_close",
}
ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"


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
        cached_path = RAW_DATA_DIR / output_filename
        if cached_path.exists():
            cached = pd.read_csv(cached_path)
            required = {"date", "open", "high", "low", "close", "volume"}
            if required.issubset(cached.columns) and not cached.empty:
                print(
                    f"efinance is temporarily unavailable; keeping validated cached "
                    f"file with {len(cached):,} rows."
                )
                return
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
        output_filename="jpm_prices_2018_2024.csv",
        description="unadjusted",
    )
    fetch_jpm_price_series_from_efinance(
        fqt=1,
        output_filename="jpm_prices_adjusted_2018_2024.csv",
        description="forward-adjusted",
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
    save_csv(dividends, RAW_DATA_DIR / "jpm_dividends_2018_2024.csv")


def fetch_jpm_news_sentiment_from_alpha_vantage() -> pd.DataFrame:
    """Download and flatten Alpha Vantage's JPM ticker-level news sentiment."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        raise RuntimeError("ALPHA_VANTAGE_API_KEY is missing.")

    start = pd.Timestamp(START_DATE)
    end = pd.Timestamp(END_DATE)
    articles = []

    def request_window(
        window_start: pd.Timestamp, window_end: pd.Timestamp
    ) -> list[dict]:
        print(f"  News window {window_start.date()} to {window_end.date()}...")
        request_params = {
            "function": "NEWS_SENTIMENT",
            "tickers": SYMBOL,
            "time_from": window_start.strftime("%Y%m%dT0000"),
            "time_to": window_end.strftime("%Y%m%dT2359"),
            "sort": "EARLIEST",
            "limit": 1000,
            "apikey": api_key,
        }
        response = None
        for attempt in range(1, 5):
            try:
                response = requests.get(
                    ALPHA_VANTAGE_URL,
                    params=request_params,
                    timeout=60,
                )
                break
            except requests.RequestException as exc:
                if attempt == 4:
                    raise RuntimeError(
                        "Alpha Vantage NEWS_SENTIMENT connection failed after "
                        f"4 attempts ({type(exc).__name__})"
                    ) from None
                delay = attempt * 5
                print(
                    f"    Connection attempt {attempt} failed; "
                    f"retrying in {delay}s..."
                )
                time.sleep(delay)
        if response is None:
            raise RuntimeError("Alpha Vantage NEWS_SENTIMENT returned no response")
        if not response.ok:
            raise RuntimeError(
                f"Alpha Vantage NEWS_SENTIMENT HTTP status {response.status_code}"
            )
        payload = response.json()
        error = (
            payload.get("Error Message")
            or payload.get("Information")
            or payload.get("Note")
        )
        if error:
            raise RuntimeError(f"Alpha Vantage NEWS_SENTIMENT API: {error}")

        feed = payload.get("feed", [])
        time.sleep(1)
        if len(feed) >= 1000:
            if window_start >= window_end:
                raise RuntimeError(
                    "Alpha Vantage returned 1,000 news items for a single day; "
                    "the response cannot be downloaded without pagination."
                )
            midpoint = (
                window_start + (window_end - window_start) / 2
            ).normalize()
            return request_window(window_start, midpoint) + request_window(
                midpoint + pd.Timedelta(days=1), window_end
            )
        return feed

    # Start with annual windows to minimize requests. Any response that reaches
    # the 1,000-item cap is split recursively so the history is not truncated.
    for year in range(start.year, end.year + 1):
        window_start = max(start, pd.Timestamp(year=year, month=1, day=1))
        window_end = min(end, pd.Timestamp(year=year, month=12, day=31))
        feed = request_window(window_start, window_end)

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
                    "overall_sentiment_score": article.get(
                        "overall_sentiment_score"
                    ),
                    "overall_sentiment_label": article.get(
                        "overall_sentiment_label"
                    ),
                    "jpm_relevance_score": ticker_entry.get("relevance_score"),
                    "jpm_sentiment_score_signed": ticker_entry.get(
                        "ticker_sentiment_score"
                    ),
                    "jpm_sentiment_label": ticker_entry.get(
                        "ticker_sentiment_label"
                    ),
                }
            )
    if not articles:
        raise RuntimeError("Alpha Vantage returned no JPM news sentiment data.")

    news = pd.DataFrame(articles)
    news["published_at_utc"] = pd.to_datetime(
        news["published_at_utc"], format="%Y%m%dT%H%M%S", errors="coerce", utc=True
    )
    numeric_columns = [
        "overall_sentiment_score",
        "jpm_relevance_score",
        "jpm_sentiment_score_signed",
    ]
    for column in numeric_columns:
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
    )
    return news.sort_values("published_at_utc").reset_index(drop=True)


def fetch_jpm_news_sentiment() -> None:
    """Download JPM news and Alpha Vantage's own sentiment scores."""
    print(f"Downloading {SYMBOL} news sentiment from Alpha Vantage...")
    news = fetch_jpm_news_sentiment_from_alpha_vantage()
    save_csv(news, RAW_DATA_DIR / "jpm_news_sentiment_2018_2024.csv")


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
    save_csv(treasury, RAW_DATA_DIR / "treasury_rates_2018_2024.csv")

    # 保存 VIX 数据
    vix = series_data["VIXCLS"].sort_values("date")
    save_csv(vix, RAW_DATA_DIR / "vix_2018_2024.csv")


def main() -> None:
    """主程序：依次下载 JPM 数据和 FRED 数据。"""
    load_env()
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    failures = []

    # 即使一个数据源失败，也继续尝试其他数据源
    for fetch_func in [
        fetch_jpm_prices_from_efinance,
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

    print("\nWeek 1 raw data pull complete.")
    print("Next step: inspect missing values and date alignment in a notebook.")


if __name__ == "__main__":
    main()
