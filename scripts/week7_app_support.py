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


def load_latest_feature_row(week5_config: dict) -> tuple[pd.DataFrame, str, str]:
    """Prefer refreshed processed data and fall back to the saved modeling data."""
    processed = resolve_project_path(week5_config["input_path"])
    modeling = resolve_project_path(week5_config["model_dataset_path"])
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
    return row, row.iloc[0]["date"].date().isoformat(), str(source.relative_to(PROJECT_ROOT))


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


def quote_route1(model, feature_row: pd.DataFrame, features: list[str], contract: ChooserParameters) -> dict[str, float]:
    predicted_volatility = float(np.clip(np.exp(model.predict(feature_row[features])[0]), 0.01, 2.0))
    option_price = simple_chooser_closed_form(replace(contract, volatility=predicted_volatility))
    return {"predicted_volatility": predicted_volatility, "option_price": option_price}


def read_refresh_status(path: Path) -> dict:
    if not path.exists():
        return {"status": "never_run"}
    return json.loads(path.read_text(encoding="utf-8"))
