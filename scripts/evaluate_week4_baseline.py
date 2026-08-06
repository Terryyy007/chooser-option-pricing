"""Week 4 BSM baseline evaluation with explicit ground-truth safeguards.

The repository's feature dataset does not contain chooser-option transactions.
This script always produces model predictions and regime diagnostics, but it
computes MAE/RMSE only when a genuine observed-price column is present.
"""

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
except ModuleNotFoundError:  # Direct execution places scripts/ on sys.path.
    from chooser_bsm import ChooserParameters, simple_chooser_closed_form


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week4_baseline.json"


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate auditable pricing errors on finite, aligned observations."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.shape != predicted_values.shape:
        raise ValueError("actual and predicted must have the same shape")
    finite = np.isfinite(actual_values) & np.isfinite(predicted_values)
    if not finite.any():
        raise ValueError("at least one finite actual/predicted pair is required")

    residual = predicted_values[finite] - actual_values[finite]
    denominator = np.sum((actual_values[finite] - actual_values[finite].mean()) ** 2)
    r_squared = (
        float("nan")
        if denominator == 0
        else 1.0 - float(np.sum(residual**2) / denominator)
    )
    return {
        "observations": int(finite.sum()),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(math.sqrt(np.mean(residual**2))),
        "mean_error": float(np.mean(residual)),
        "max_absolute_error": float(np.max(np.abs(residual))),
        "r_squared": r_squared,
    }


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_baseline(
    frame: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create daily closed-form prices and optional observed-price metrics."""
    columns = config["columns"]
    required_keys = [
        "date",
        "spot",
        "risk_free_rate",
        "volatility",
        "dividend_yield",
        "vix",
        "sentiment",
        "sentiment_available",
    ]
    required_columns = [columns[key] for key in required_keys]
    missing = [name for name in required_columns if name not in frame.columns]
    if missing:
        raise ValueError(f"missing required input columns: {missing}")

    work = frame.copy()
    numeric_columns = required_columns[1:]
    for name in numeric_columns:
        work[name] = pd.to_numeric(work[name], errors="coerce")
    work[columns["date"]] = pd.to_datetime(work[columns["date"]], errors="coerce")
    before = len(work)
    work = work.dropna(subset=required_columns[:6]).copy()
    if work.empty:
        raise ValueError("no rows remain after required model inputs are validated")

    contract = config["contract"]
    rate_divisor = float(
        config.get("parameter_transforms", {}).get(
            "risk_free_rate_divisor", 1.0
        )
    )
    work["bsm_chooser_price"] = [
        simple_chooser_closed_form(
            ChooserParameters(
                spot=float(row[columns["spot"]]),
                strike=float(contract["strike"]),
                risk_free_rate=float(row[columns["risk_free_rate"]]) / rate_divisor,
                dividend_yield=float(row[columns["dividend_yield"]]),
                volatility=float(row[columns["volatility"]]),
                choice_time=float(contract["choice_time"]),
                maturity=float(contract["maturity"]),
            )
        )
        for _, row in work.iterrows()
    ]

    quantile = float(config["regimes"]["high_volatility_quantile"])
    vix_threshold = float(work[columns["vix"]].quantile(quantile))
    work["volatility_regime"] = np.where(
        work[columns["vix"]] >= vix_threshold, "high", "normal"
    )
    work["sentiment_coverage"] = np.where(
        work[columns["sentiment_available"]] == 1, "available", "unavailable"
    )

    actual_column = columns["actual_price"]
    actual_rows = 0
    if actual_column in work.columns:
        work[actual_column] = pd.to_numeric(work[actual_column], errors="coerce")
        actual_rows = int(work[actual_column].notna().sum())

    report: dict[str, Any] = {
        "evaluation_status": (
            "complete" if actual_rows else "blocked_missing_actual_prices"
        ),
        "ground_truth": {
            "required_column": actual_column,
            "observed_rows": actual_rows,
            "note": (
                "MAE/RMSE use only non-missing observed chooser-option prices."
                if actual_rows
                else "No observed chooser-option transaction price is present; "
                "MAE/RMSE are intentionally not fabricated."
            ),
        },
        "data": {
            "input_rows": before,
            "model_rows": len(work),
            "dropped_rows": before - len(work),
            "start_date": work[columns["date"]].min().date().isoformat(),
            "end_date": work[columns["date"]].max().date().isoformat(),
        },
        "contract": contract,
        "prediction_benchmark": {
            "mean": float(work["bsm_chooser_price"].mean()),
            "median": float(work["bsm_chooser_price"].median()),
            "minimum": float(work["bsm_chooser_price"].min()),
            "maximum": float(work["bsm_chooser_price"].max()),
        },
        "limitation_diagnostics": {
            "high_volatility_definition": f"VIX >= {quantile:.0%} sample quantile",
            "vix_threshold": vix_threshold,
            "rows_by_volatility_regime": {
                str(key): int(value)
                for key, value in work["volatility_regime"].value_counts().items()
            },
            "mean_prediction_by_volatility_regime": {
                str(key): float(value)
                for key, value in work.groupby("volatility_regime")[
                    "bsm_chooser_price"
                ].mean().items()
            },
            "rows_by_sentiment_coverage": {
                str(key): int(value)
                for key, value in work["sentiment_coverage"].value_counts().items()
            },
            "sentiment_used_by_bsm": False,
            "sentiment_gap_note": (
                "BSM has no sentiment input; impact cannot be evaluated without "
                "observed chooser prices."
            ),
        },
        "metrics": None,
        "metrics_by_volatility_regime": None,
        "metrics_by_sentiment_coverage": None,
    }

    if actual_rows:
        observed = work.dropna(subset=[actual_column]).copy()
        report["metrics"] = error_metrics(
            observed[actual_column].to_numpy(),
            observed["bsm_chooser_price"].to_numpy(),
        )
        report["metrics_by_volatility_regime"] = {
            str(name): error_metrics(
                group[actual_column].to_numpy(),
                group["bsm_chooser_price"].to_numpy(),
            )
            for name, group in observed.groupby("volatility_regime")
        }
        report["metrics_by_sentiment_coverage"] = {
            str(name): error_metrics(
                group[actual_column].to_numpy(),
                group["bsm_chooser_price"].to_numpy(),
            )
            for name, group in observed.groupby("sentiment_coverage")
        }

    work[columns["date"]] = work[columns["date"]].dt.strftime("%Y-%m-%d")
    output_columns = required_columns + [
        "bsm_chooser_price",
        "volatility_regime",
        "sentiment_coverage",
    ]
    if actual_column in work.columns:
        output_columns.append(actual_column)
    return work[output_columns], _json_safe(report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Week 4 BSM benchmark")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--predictions-output", type=Path)
    parser.add_argument("--metrics-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    input_path = args.input or _resolve(config["input_path"])
    predictions_path = args.predictions_output or _resolve(
        config["output_predictions_path"]
    )
    metrics_path = args.metrics_output or _resolve(config["output_metrics_path"])

    predictions, report = build_baseline(pd.read_csv(input_path), config)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    metrics_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved predictions to {predictions_path}")
    print(f"Saved evaluation to {metrics_path}")


if __name__ == "__main__":
    main()
