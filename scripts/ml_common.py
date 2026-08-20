"""Shared data, model, pricing, and metric utilities for Weeks 5 and 6."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

try:
    from scripts.chooser_bsm import ChooserParameters, simple_chooser_closed_form
except ModuleNotFoundError:
    from chooser_bsm import ChooserParameters, simple_chooser_closed_form


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEEK5_CONFIG = PROJECT_ROOT / "config" / "week5_ml.json"


class ModelingDataError(ValueError):
    """Raised when the Week 5/6 modeling dataset violates an invariant."""


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def forward_realized_volatility(
    log_returns: pd.Series,
    horizon: int,
    annualization_factor: int = 252,
) -> pd.Series:
    """Annualized volatility from returns t+1 through t+horizon."""
    if horizon < 2:
        raise ValueError("horizon must be at least 2")
    numeric = pd.to_numeric(log_returns, errors="coerce")
    future_sum = sum(numeric.shift(-step).pow(2) for step in range(1, horizon + 1))
    return np.sqrt(float(annualization_factor) / horizon * future_sum)


def validate_feature_schema(frame: pd.DataFrame, feature_names: Iterable[str]) -> None:
    expected = list(feature_names)
    missing = sorted(set(expected).difference(frame.columns))
    if missing:
        raise ModelingDataError(f"Week 2 features are missing: {missing}")
    non_numeric = [name for name in expected if not pd.api.types.is_numeric_dtype(frame[name])]
    if non_numeric:
        raise ModelingDataError(f"Week 2 features must be numeric: {non_numeric}")
    if frame[expected].isna().any().any():
        missing_counts = frame[expected].isna().sum()
        raise ModelingDataError(
            f"Week 2 features contain missing values: {missing_counts[missing_counts > 0].to_dict()}"
        )


def build_modeling_frame(config: dict[str, Any]) -> pd.DataFrame:
    input_path = resolve_project_path(config["input_path"])
    frame = pd.read_csv(input_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    frame = frame.loc[
        frame["date"].between(config["start_date"], config["end_date"])
    ].copy()
    if "jpm_sentiment_available" in frame:
        frame = frame.loc[frame["jpm_sentiment_available"] == 1].copy()
    validate_feature_schema(frame, config["features"])
    frame["future_realized_vol_20d"] = forward_realized_volatility(
        frame["log_return"],
        int(config["volatility_target_horizon"]),
        int(config["annualization_factor"]),
    )
    frame = frame.dropna(subset=["future_realized_vol_20d"]).reset_index(drop=True)
    if (frame["future_realized_vol_20d"] <= 0).any():
        raise ModelingDataError("future volatility target must be positive")
    return frame


def assign_purged_splits(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Assign chronological 70/15/15 splits and purge label-overlap rows."""
    settings = config["split"]
    n_rows = len(frame)
    first_cut = int(n_rows * float(settings["train_fraction"]))
    second_cut = int(
        n_rows
        * (float(settings["train_fraction"]) + float(settings["validation_fraction"]))
    )
    gap = int(settings["purge_gap"])
    if first_cut <= gap or second_cut - first_cut <= gap or second_cut >= n_rows:
        raise ModelingDataError("not enough rows for the configured purged split")

    result = frame.copy()
    result["split"] = "purged"
    result.loc[result.index < first_cut - gap, "split"] = "train"
    result.loc[(result.index >= first_cut) & (result.index < second_cut - gap), "split"] = "validation"
    result.loc[result.index >= second_cut, "split"] = "test"
    return result


def split_manifest(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "method": "chronological_70_15_15_with_purge_gap",
        "purge_gap_trading_days": int(config["split"]["purge_gap"]),
        "volatility_target_horizon": int(config["volatility_target_horizon"]),
        "total_labeled_rows": len(frame),
        "splits": {},
    }
    for name in ["train", "validation", "test", "purged"]:
        group = frame.loc[frame["split"] == name]
        manifest["splits"][name] = {
            "observations": len(group),
            "start_date": group["date"].min().date().isoformat() if not group.empty else None,
            "end_date": group["date"].max().date().isoformat() if not group.empty else None,
        }
    return manifest


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual_array, predicted_array)),
        "rmse": float(math.sqrt(mean_squared_error(actual_array, predicted_array))),
        "r2": float(r2_score(actual_array, predicted_array)),
    }


def qlike(actual_vol: np.ndarray, predicted_vol: np.ndarray) -> float:
    actual_variance = np.square(np.clip(np.asarray(actual_vol, dtype=float), 1e-8, None))
    predicted_variance = np.square(np.clip(np.asarray(predicted_vol, dtype=float), 1e-8, None))
    ratio = actual_variance / predicted_variance
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def make_route1_model(parameters: dict[str, Any]) -> Pipeline:
    return Pipeline(
        [
            ("drop_constant", VarianceThreshold()),
            ("model", RandomForestRegressor(**parameters)),
        ]
    )


def make_route2_model(parameters: dict[str, Any]) -> Pipeline:
    return Pipeline(
        [
            ("drop_constant", VarianceThreshold()),
            ("model", GradientBoostingRegressor(**parameters)),
        ]
    )


def chooser_prices_from_volatility(
    frame: pd.DataFrame,
    volatility: np.ndarray | pd.Series,
    config: dict[str, Any],
) -> np.ndarray:
    contract = config["contract"]
    rate_divisor = float(config["risk_free_rate_divisor"])
    prices: list[float] = []
    for (_, row), sigma in zip(frame.iterrows(), np.asarray(volatility, dtype=float)):
        parameters = ChooserParameters(
            spot=float(row[config["spot_column"]]),
            strike=float(contract["strike"]),
            risk_free_rate=float(row[config["risk_free_rate_column"]]) / rate_divisor,
            dividend_yield=float(row[config["dividend_yield_column"]]),
            volatility=float(np.clip(sigma, 0.01, 2.0)),
            choice_time=float(contract["choice_time"]),
            maturity=float(contract["maturity"]),
        )
        prices.append(simple_chooser_closed_form(parameters))
    return np.asarray(prices)


def load_labeled_modeling_frame(config: dict[str, Any]) -> pd.DataFrame:
    path = resolve_project_path(config["model_dataset_path"])
    if not path.exists():
        raise FileNotFoundError(f"Missing modeling dataset: {path}. Run generate_week5_mc_labels.py first.")
    frame = pd.read_csv(path, parse_dates=["date"])
    required = {"split", "future_realized_vol_20d", "actual_mc_price"}
    missing = required.difference(frame.columns)
    if missing:
        raise ModelingDataError(f"Modeling dataset is missing columns: {sorted(missing)}")
    validate_feature_schema(frame, config["features"])
    return frame.sort_values("date").reset_index(drop=True)
