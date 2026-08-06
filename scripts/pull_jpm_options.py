"""Download historical JPM option chains for the Week 4 replication test."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

try:
    from scripts.pull_raw_data import load_env
except ModuleNotFoundError:
    from pull_raw_data import load_env


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week4_baseline.json"
ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"


def fetch_historical_chain(
    quote_date: str,
    api_key: str,
    symbol: str = "JPM",
    session: Any = requests,
) -> pd.DataFrame:
    """Fetch one complete historical option chain without logging the API key."""
    response = session.get(
        ALPHA_VANTAGE_URL,
        params={
            "function": "HISTORICAL_OPTIONS",
            "symbol": symbol,
            "date": quote_date,
            "apikey": api_key,
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    message = (
        payload.get("Error Message")
        or payload.get("Information")
        or payload.get("Note")
    )
    if message:
        safe_message = str(message).replace(api_key, "<redacted>")
        if "premium" in safe_message.lower():
            raise PermissionError(
                "Alpha Vantage HISTORICAL_OPTIONS requires a premium plan."
            )
        raise RuntimeError(f"Alpha Vantage options API: {safe_message}")
    rows = payload.get("data", [])
    if not rows:
        raise RuntimeError(f"No JPM option chain returned for {quote_date}")
    chain = pd.DataFrame(rows)
    chain.insert(0, "quote_date", quote_date)
    return chain


def selected_dates(features: pd.DataFrame, settings: dict[str, Any]) -> list[str]:
    """Select actual JPM trading dates at a weekly-equivalent interval."""
    dates = pd.to_datetime(features["date"], errors="coerce").dropna()
    start = pd.Timestamp(settings["start_date"])
    end = pd.Timestamp(settings["end_date"])
    eligible = dates.loc[dates.between(start, end)].drop_duplicates().sort_values()
    step = int(settings.get("sample_every_n_trading_days", 5))
    if step < 1:
        raise ValueError("sample_every_n_trading_days must be positive")
    return eligible.iloc[::step].dt.strftime("%Y-%m-%d").tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Week 4 JPM option chains")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    settings = config["historical_options"]
    features_path = PROJECT_ROOT / config["input_path"]
    output_directory = PROJECT_ROOT / config["options_directory"]
    output_directory.mkdir(parents=True, exist_ok=True)

    load_env()
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "")
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("ALPHA_VANTAGE_API_KEY is not configured")

    dates = selected_dates(pd.read_csv(features_path, usecols=["date"]), settings)
    completed: list[str] = []
    for quote_date in dates:
        output_path = output_directory / f"JPM_{quote_date}.csv"
        if output_path.exists() and not args.overwrite:
            completed.append(quote_date)
            continue
        try:
            chain = fetch_historical_chain(
                quote_date, api_key, symbol=settings.get("symbol", "JPM")
            )
        except PermissionError as exc:
            manifest = {
                "status": "blocked_premium_options_data",
                "source": settings["source"],
                "requested_dates": dates,
                "completed_dates": completed,
                "message": str(exc),
            }
            (output_directory / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            raise SystemExit(str(exc)) from None
        chain.to_csv(output_path, index=False)
        completed.append(quote_date)
        time.sleep(0.85)

    manifest = {
        "status": "complete",
        "source": settings["source"],
        "requested_dates": dates,
        "completed_dates": completed,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(completed)} historical JPM option chains")


if __name__ == "__main__":
    main()
