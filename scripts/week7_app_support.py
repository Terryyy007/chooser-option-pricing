"""Shared loading and pricing helpers for the Week 7 Streamlit prototype."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from scripts.chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from scripts.ml_common import PROJECT_ROOT, load_json, resolve_project_path
except ModuleNotFoundError:
    from chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from ml_common import PROJECT_ROOT, load_json, resolve_project_path


def load_env_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def missing_api_keys(env_path: Path = PROJECT_ROOT / ".env") -> list[str]:
    file_values = load_env_values(env_path)
    missing = []
    for key in ["FRED_API_KEY", "ALPHA_VANTAGE_API_KEY"]:
        value = os.getenv(key) or file_values.get(key, "")
        if not value or value.startswith("your_"):
            missing.append(key)
    return missing


def load_latest_feature_row(
    week5_config: dict, source_preference: str = "auto"
) -> tuple[pd.DataFrame, str, str]:
    """Load one complete valuation row from the requested data source."""
    processed = resolve_project_path(week5_config["input_path"])
    modeling = resolve_project_path(week5_config["model_dataset_path"])
    if source_preference not in {"auto", "processed", "modeling"}:
        raise ValueError(f"Unknown source preference: {source_preference}")
    if source_preference == "modeling":
        source = modeling
    elif source_preference == "processed":
        source = processed if processed.exists() else modeling
    else:
        source = processed if processed.exists() else modeling
    if not source.exists():
        raise FileNotFoundError("No processed or modeling feature dataset is available")
    frame = pd.read_csv(source, parse_dates=["date"]).sort_values("date")
    features = list(week5_config["features"])
    missing = sorted(set(features + [week5_config["spot_column"]]).difference(frame.columns))
    if missing:
        raise ValueError(f"Feature dataset is missing columns: {missing}")
    valid = frame.dropna(subset=features + [week5_config["spot_column"]])
    if valid.empty:
        raise ValueError("Feature dataset has no complete row for Route 1")
    row = valid.tail(1).copy()
    try:
        source_label = str(source.relative_to(PROJECT_ROOT))
    except ValueError:
        source_label = str(source)
    return row, row.iloc[0]["date"].date().isoformat(), source_label


def load_route1_assets(
    week5_path: Path = PROJECT_ROOT / "config" / "week5_ml.json",
    week6_path: Path = PROJECT_ROOT / "config" / "week6_tuning.json",
    week3_path: Path = PROJECT_ROOT / "config" / "week3_bsm_chooser.json",
):
    week5 = load_json(week5_path)
    week6 = load_json(week6_path)
    week3 = load_json(week3_path)
    model_path = resolve_project_path(week6["outputs"]["models_directory"]) / "route1_random_forest_final.pkl"
    return week5, joblib.load(model_path), ChooserParameters(**week3["parameters"])


def market_inputs_from_feature_row(feature_row: pd.DataFrame, week5_config: dict) -> dict[str, float]:
    """Return BSM market inputs from the same row used by Route 1."""
    row = feature_row.iloc[0]
    return {
        "spot": float(row[week5_config["spot_column"]]),
        "risk_free_rate_pct": float(row[week5_config["risk_free_rate_column"]]),
        "dividend_yield_pct": float(row[week5_config["dividend_yield_column"]]) * 100.0,
    }


def contract_with_market_inputs(
    paper_contract: ChooserParameters,
    spot: float,
    risk_free_rate_pct: float,
    dividend_yield_pct: float,
    rate_divisor: float = 100.0,
) -> ChooserParameters:
    """Change only market inputs while preserving the fixed paper contract."""
    return replace(
        paper_contract,
        spot=spot,
        risk_free_rate=risk_free_rate_pct / rate_divisor,
        dividend_yield=dividend_yield_pct / 100.0,
    )


def quote_route1(model, feature_row: pd.DataFrame, features: list[str], contract: ChooserParameters) -> dict[str, float]:
    predicted_volatility = float(np.clip(np.exp(model.predict(feature_row[features])[0]), 0.01, 2.0))
    option_price = simple_chooser_closed_form(replace(contract, volatility=predicted_volatility))
    return {"predicted_volatility": predicted_volatility, "option_price": option_price}


def empirical_interval(price: float, margin: float) -> tuple[float, float]:
    """Apply a non-negative, symmetric historical absolute-error margin."""
    return max(0.0, float(price) - float(margin)), float(price) + float(margin)


def quote_dual(
    model,
    feature_row: pd.DataFrame,
    features: list[str],
    contract: ChooserParameters,
    uncertainty: dict,
    current_volatility_column: str = "realized_vol_20d",
) -> dict[str, float | list[float]]:
    """Return current-vol BSM and hybrid RF-volatility + BSM prices."""
    row = feature_row.iloc[0]
    current_volatility = float(np.clip(row[current_volatility_column], 0.01, 2.0))
    predicted_volatility = float(np.clip(np.exp(model.predict(feature_row[features])[0]), 0.01, 2.0))
    baseline = float(simple_chooser_closed_form(replace(contract, volatility=current_volatility)))
    hybrid = float(simple_chooser_closed_form(replace(contract, volatility=predicted_volatility)))
    baseline_interval = empirical_interval(baseline, uncertainty["baseline_bsm_margin_usd"])
    hybrid_interval = empirical_interval(hybrid, uncertainty["hybrid_ml_bsm_margin_usd"])
    return {
        "baseline_bsm_price": baseline,
        "hybrid_ml_bsm_price": hybrid,
        "current_volatility": current_volatility,
        "predicted_volatility": predicted_volatility,
        "price_difference": hybrid - baseline,
        "price_difference_pct": (hybrid / baseline - 1.0) * 100.0 if baseline else 0.0,
        "baseline_error_margin": float(uncertainty["baseline_bsm_margin_usd"]),
        "hybrid_error_margin": float(uncertainty["hybrid_ml_bsm_margin_usd"]),
        "baseline_interval": [float(baseline_interval[0]), float(baseline_interval[1])],
        "hybrid_interval": [float(hybrid_interval[0]), float(hybrid_interval[1])],
    }


def evaluate_model_support(
    feature_row: pd.DataFrame,
    support: dict,
    overrides: dict[str, float] | None = None,
) -> dict:
    """Compare one quote row with train+validation min/max support."""
    row = feature_row.iloc[0]
    overrides = overrides or {}
    breaches = []
    for name, bounds in support["features"].items():
        if name in overrides:
            value = float(overrides[name])
        elif name in row.index and pd.notna(row[name]):
            value = float(row[name])
        else:
            continue
        if value < bounds["minimum"] or value > bounds["maximum"]:
            breaches.append(
                {
                    "feature": name,
                    "value": value,
                    "minimum": float(bounds["minimum"]),
                    "maximum": float(bounds["maximum"]),
                }
            )
    return {
        "status": "out_of_distribution" if breaches else "within_development_range",
        "breach_count": len(breaches),
        "checked_count": len(support["features"]),
        "breaches": breaches,
        "support_scope": support["scope"],
        "model_training_cutoff": support["model_training_cutoff"],
    }


def read_refresh_status(path: Path) -> dict:
    if not path.exists():
        return {"status": "never_run"}
    return json.loads(path.read_text(encoding="utf-8"))
