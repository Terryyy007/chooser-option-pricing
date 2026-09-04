from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests
import efinance as ef


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"


def unavailable(message: str) -> None:
    """Skip conditional live checks under pytest, but fail the manual checker."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        import pytest

        pytest.skip(message)
    raise RuntimeError(message)


def configure_certificates() -> None:
    candidates = [
        Path(sys.base_prefix) / "Lib" / "site-packages" / "certifi" / "cacert.pem",
        Path(sys.prefix) / "Lib" / "site-packages" / "certifi" / "cacert.pem",
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.as_posix().isascii():
            cert_path = str(candidate)
            os.environ.setdefault("SSL_CERT_FILE", cert_path)
            os.environ.setdefault("REQUESTS_CA_BUNDLE", cert_path)
            os.environ.setdefault("CURL_CA_BUNDLE", cert_path)
            try:
                import certifi

                certifi.where = lambda: cert_path
                if hasattr(certifi, "core"):
                    certifi.core.where = lambda: cert_path
            except Exception:
                pass
            return

    try:
        import certifi

        source = Path(certifi.where())
        target = Path(tempfile.gettempdir()) / "chooser_option_cacert.pem"
        shutil.copyfile(source, target)
        cert_path = str(target)
        os.environ.setdefault("SSL_CERT_FILE", cert_path)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", cert_path)
        os.environ.setdefault("CURL_CA_BUNDLE", cert_path)
        certifi.where = lambda: cert_path
        if hasattr(certifi, "core"):
            certifi.core.where = lambda: cert_path
    except Exception:
        pass


def load_env(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def fetch_fred_series(series_id: str, start: str, end: str) -> pd.DataFrame:
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        unavailable("FRED_API_KEY is missing; live FRED integration was not tested.")

    url = "https://api.stlouisfed.org/fred/series/observations"
    try:
        response = requests.get(
            url,
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start,
                "observation_end": end,
            },
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"FRED connection failed: {type(exc).__name__}") from exc

    payload = response.json()
    if "observations" not in payload:
        raise RuntimeError(f"Unexpected FRED response for {series_id}: {payload}")

    data = pd.DataFrame(payload["observations"])
    data = data[["date", "value"]]
    data["value"] = pd.to_numeric(data["value"].replace(".", pd.NA), errors="coerce")
    return data


def test_efinance_connection() -> None:
    print("Testing efinance connection for JPM...")
    data = pd.DataFrame()
    last_error = None
    for attempt in range(1, 4):
        try:
            data = ef.stock.get_quote_history(
                "106.JPM",
                beg="20240101",
                end="20240110",
                klt=101,
                fqt=0,
                quote_id_mode=True,
                use_id_cache=False,
            )
            if not data.empty:
                break
        except Exception as exc:
            last_error = exc
        if attempt < 3:
            delay = attempt * 3
            print(f"efinance attempt {attempt} failed; retrying in {delay}s...")
            time.sleep(delay)
    if data.empty:
        detail = f": {last_error}" if last_error else ""
        unavailable(f"efinance returned no JPM daily data{detail}")
    print("efinance OK.")
    print(f"Received {len(data)} daily JPM rows.")
    print(data.head())


def test_alpha_vantage_dividends_connection() -> None:
    print("\nTesting Alpha Vantage dividend connection for JPM...")
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        unavailable("ALPHA_VANTAGE_API_KEY is missing; live dividend integration was not tested.")
    response = requests.get(
        ALPHA_VANTAGE_URL,
        params={"function": "DIVIDENDS", "symbol": "JPM", "apikey": api_key},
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
    print(f"Alpha Vantage dividends OK. Received {len(rows)} records.")


def test_fred_connection() -> None:
    print("\nTesting FRED connection for 10-year Treasury yield...")
    data = fetch_fred_series("DGS10", start="2024-01-01", end="2024-01-10")

    if data.empty:
        raise RuntimeError("FRED returned no DGS10 data.")

    print("FRED OK.")
    print(data.head())


def main() -> None:
    configure_certificates()
    load_env()
    failures = []

    for test_func in [
        test_fred_connection,
        test_efinance_connection,
        test_alpha_vantage_dividends_connection,
    ]:
        try:
            test_func()
        except Exception as exc:
            failures.append(f"{test_func.__name__}: {exc}")
            print(f"\nFAILED: {exc}")

    if failures:
        print("\nSome API connection tests failed:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)

    print("\nAll API connection tests passed.")


if __name__ == "__main__":
    main()
