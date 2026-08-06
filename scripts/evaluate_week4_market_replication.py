"""Evaluate BSM chooser prices against a two-option JPM market replication."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts.chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from scripts.evaluate_week4_baseline import error_metrics
except ModuleNotFoundError:
    from chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from evaluate_week4_baseline import error_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week4_baseline.json"


def normalize_chain(frame: pd.DataFrame, quote_date: str) -> pd.DataFrame:
    """Normalize Alpha Vantage/Cboe-style option-chain columns."""
    aliases = {
        "expiration": ["expiration", "expiry"],
        "strike": ["strike"],
        "type": ["type", "option_type"],
        "bid": ["bid", "bid_1545", "bid_eod"],
        "ask": ["ask", "ask_1545", "ask_eod"],
    }
    rename: dict[str, str] = {}
    lowered = {str(name).lower(): str(name) for name in frame.columns}
    for target, candidates in aliases.items():
        source = next((lowered[name] for name in candidates if name in lowered), None)
        if source is None:
            raise ValueError(f"option chain is missing {target}: {candidates}")
        rename[source] = target
    work = frame.rename(columns=rename).copy()
    work["quote_date"] = pd.Timestamp(quote_date)
    work["expiration"] = pd.to_datetime(work["expiration"], errors="coerce")
    work["strike"] = pd.to_numeric(work["strike"], errors="coerce")
    work["bid"] = pd.to_numeric(work["bid"], errors="coerce")
    work["ask"] = pd.to_numeric(work["ask"], errors="coerce")
    work["type"] = work["type"].astype(str).str.lower().replace({"c": "call", "p": "put"})
    return work.dropna(subset=["expiration", "strike", "bid", "ask"]).loc[
        lambda x: (x["bid"] >= 0) & (x["ask"] >= x["bid"])
    ]


def nearest_expiration(
    chain: pd.DataFrame, target: pd.Timestamp, max_gap_days: int
) -> pd.Timestamp:
    expirations = pd.Series(chain["expiration"].drop_duplicates())
    if expirations.empty:
        raise ValueError("option chain has no valid expirations")
    gaps = (expirations - target).abs().dt.days
    selected = pd.Timestamp(expirations.iloc[int(gaps.argmin())])
    if abs((selected - target).days) > max_gap_days:
        raise ValueError(f"no expiration within {max_gap_days} days of {target.date()}")
    return selected


def interpolated_quote(
    chain: pd.DataFrame,
    option_type: str,
    expiration: pd.Timestamp,
    target_strike: float,
    max_strike_gap: float,
) -> dict[str, Any]:
    """Return exact or linearly interpolated bid/ask at the requested strike."""
    subset = chain.loc[
        (chain["type"] == option_type) & (chain["expiration"] == expiration)
    ].sort_values("strike")
    if subset.empty:
        raise ValueError(f"no {option_type} contracts for {expiration.date()}")

    exact = subset.loc[np.isclose(subset["strike"], target_strike, atol=1e-9)]
    if not exact.empty:
        row = exact.iloc[0]
        return {
            "bid": float(row["bid"]),
            "ask": float(row["ask"]),
            "lower_strike": float(row["strike"]),
            "upper_strike": float(row["strike"]),
            "interpolated": False,
        }

    lower = subset.loc[subset["strike"] < target_strike].tail(1)
    upper = subset.loc[subset["strike"] > target_strike].head(1)
    if lower.empty or upper.empty:
        raise ValueError(f"target strike {target_strike:.4f} is not bracketed")
    low = lower.iloc[0]
    high = upper.iloc[0]
    if max(target_strike - low["strike"], high["strike"] - target_strike) > max_strike_gap:
        raise ValueError(f"strike interpolation gap exceeds {max_strike_gap}")
    weight = (target_strike - low["strike"]) / (high["strike"] - low["strike"])
    return {
        "bid": float(low["bid"] + weight * (high["bid"] - low["bid"])),
        "ask": float(low["ask"] + weight * (high["ask"] - low["ask"])),
        "lower_strike": float(low["strike"]),
        "upper_strike": float(high["strike"]),
        "interpolated": True,
    }


def replicate_one_date(
    feature: pd.Series, chain_frame: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """Build the call-plus-adjusted-put market proxy for one valuation date."""
    columns = config["columns"]
    contract = config["contract"]
    settings = config["historical_options"]
    quote_date = pd.Timestamp(feature[columns["date"]])
    target_choice = quote_date + pd.Timedelta(days=365 * float(contract["choice_time"]))
    target_maturity = quote_date + pd.Timedelta(days=365 * float(contract["maturity"]))
    chain = normalize_chain(chain_frame, quote_date.date().isoformat())
    choice_expiration = nearest_expiration(
        chain, target_choice, int(settings["max_expiration_gap_days"])
    )
    maturity_expiration = nearest_expiration(
        chain, target_maturity, int(settings["max_expiration_gap_days"])
    )
    choice_time = (choice_expiration - quote_date).days / 365.0
    maturity = (maturity_expiration - quote_date).days / 365.0
    if maturity <= choice_time:
        raise ValueError("matched final expiration must follow choice expiration")

    rate = float(feature[columns["risk_free_rate"]]) / float(
        config["parameter_transforms"]["risk_free_rate_divisor"]
    )
    dividend_yield = float(feature[columns["dividend_yield"]])
    strike = float(contract["strike"])
    remaining = maturity - choice_time
    adjusted_strike = strike * math.exp(-(rate - dividend_yield) * remaining)
    call = interpolated_quote(
        chain, "call", maturity_expiration, strike, float(settings["max_strike_gap"])
    )
    put = interpolated_quote(
        chain, "put", choice_expiration, adjusted_strike, float(settings["max_strike_gap"])
    )
    put_weight = math.exp(-dividend_yield * remaining)
    market_bid = call["bid"] + put_weight * put["bid"]
    market_ask = call["ask"] + put_weight * put["ask"]
    parameters = ChooserParameters(
        spot=float(feature[columns["spot"]]),
        strike=strike,
        risk_free_rate=rate,
        dividend_yield=dividend_yield,
        volatility=float(feature[columns["volatility"]]),
        choice_time=choice_time,
        maturity=maturity,
    )
    return {
        "date": quote_date.date().isoformat(),
        "choice_expiration": choice_expiration.date().isoformat(),
        "maturity_expiration": maturity_expiration.date().isoformat(),
        "strike": strike,
        "adjusted_put_strike": adjusted_strike,
        "put_lower_strike": put["lower_strike"],
        "put_upper_strike": put["upper_strike"],
        "put_interpolated": put["interpolated"],
        "market_replication_bid": market_bid,
        "market_replication_ask": market_ask,
        "market_replication_mid": 0.5 * (market_bid + market_ask),
        "market_replication_spread": market_ask - market_bid,
        "bsm_chooser_price": simple_chooser_closed_form(parameters),
        "vix_close": float(feature[columns["vix"]]),
        "sentiment_available": int(feature[columns["sentiment_available"]]),
    }


def evaluate_available_chains(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    features = pd.read_csv(PROJECT_ROOT / config["input_path"])
    features[config["columns"]["date"]] = pd.to_datetime(
        features[config["columns"]["date"]]
    )
    feature_by_date = features.set_index(config["columns"]["date"])
    options_directory = PROJECT_ROOT / config["options_directory"]
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for path in sorted(options_directory.glob("JPM_*.csv")):
        quote_date = pd.Timestamp(path.stem.removeprefix("JPM_"))
        if quote_date not in feature_by_date.index:
            failures.append({"date": quote_date.date().isoformat(), "reason": "missing feature row"})
            continue
        try:
            rows.append(replicate_one_date(feature_by_date.loc[quote_date], pd.read_csv(path), config))
        except ValueError as exc:
            failures.append({"date": quote_date.date().isoformat(), "reason": str(exc)})

    result_columns = [
        "date", "choice_expiration", "maturity_expiration", "strike",
        "adjusted_put_strike", "put_lower_strike", "put_upper_strike",
        "put_interpolated", "market_replication_bid", "market_replication_ask",
        "market_replication_mid", "market_replication_spread",
        "bsm_chooser_price", "vix_close", "sentiment_available",
    ]
    result = pd.DataFrame(rows, columns=result_columns)
    manifest_path = options_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if result.empty:
        return result, {
            "evaluation_status": manifest.get("status", "blocked_missing_option_chains"),
            "observations": 0,
            "metrics_vs_market_mid": None,
            "failed_matches": failures,
            "data_source": config["historical_options"]["source"],
            "label_definition": "call(K,T2) + exp(-q*(T2-T1))*put(K*,T1)",
        }

    vix_quantile = float(config["regimes"]["high_volatility_quantile"])
    vix_threshold = float(
        pd.to_numeric(features[config["columns"]["vix"]], errors="coerce").quantile(
            vix_quantile
        )
    )
    result["volatility_regime"] = np.where(
        result["vix_close"] >= vix_threshold, "high", "normal"
    )
    result["sentiment_coverage"] = np.where(
        result["sentiment_available"] == 1, "available", "unavailable"
    )
    result["pricing_error"] = result["bsm_chooser_price"] - result["market_replication_mid"]
    metrics = error_metrics(
        result["market_replication_mid"].to_numpy(), result["bsm_chooser_price"].to_numpy()
    )
    metrics_by_volatility = {
        str(name): error_metrics(
            group["market_replication_mid"].to_numpy(),
            group["bsm_chooser_price"].to_numpy(),
        )
        for name, group in result.groupby("volatility_regime")
    }
    metrics_by_sentiment = {
        str(name): error_metrics(
            group["market_replication_mid"].to_numpy(),
            group["bsm_chooser_price"].to_numpy(),
        )
        for name, group in result.groupby("sentiment_coverage")
    }
    return result, {
        "evaluation_status": "complete",
        "observations": len(result),
        "metrics_vs_market_mid": metrics,
        "metrics_by_volatility_regime": metrics_by_volatility,
        "metrics_by_sentiment_coverage": metrics_by_sentiment,
        "vix_high_threshold": vix_threshold,
        "mean_market_bid_ask_spread": float(result["market_replication_spread"].mean()),
        "failed_matches": failures,
        "data_source": config["historical_options"]["source"],
        "label_definition": "call(K,T2) + exp(-q*(T2-T1))*put(K*,T1)",
        "caveat": "Listed JPM options are American-style; this is a market proxy for a European simple chooser.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the replicated chooser market price")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows, report = evaluate_available_chains(config)
    rows_path = PROJECT_ROOT / config["market_replication_output_path"]
    report_path = PROJECT_ROOT / config["market_evaluation_output_path"]
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(rows_path, index=False)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
