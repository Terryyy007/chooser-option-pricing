"""Build deterministic Week 8 uncertainty, support, and diagnostic artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts.ml_common import PROJECT_ROOT, load_json, resolve_project_path, write_json
except ModuleNotFoundError:
    from ml_common import PROJECT_ROOT, load_json, resolve_project_path, write_json


RESULTS = PROJECT_ROOT / "week 8 results"


def empirical_margin(values: pd.Series, quantile: float = 0.90) -> float:
    """Return a conservative observed absolute-error quantile."""
    errors = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if errors.size == 0:
        raise ValueError("Cannot estimate an empirical margin from no observations")
    return float(np.quantile(errors, quantile, method="higher"))


def build() -> dict:
    week5 = load_json(PROJECT_ROOT / "config" / "week5_ml.json")
    frame = pd.read_csv(resolve_project_path(week5["model_dataset_path"]), parse_dates=["date"])
    predictions = pd.read_csv(PROJECT_ROOT / "week 6 results" / "test_predictions.csv")
    metrics = load_json(PROJECT_ROOT / "week 6 results" / "comparative_metrics.json")

    development = frame.loc[frame["split"].isin(["train", "validation"])].copy()
    test = frame.loc[frame["split"] == "test"].copy().reset_index(drop=True)
    support_columns = [week5["spot_column"], *week5["features"]]
    feature_support = {}
    for column in support_columns:
        values = pd.to_numeric(development[column], errors="coerce").dropna()
        feature_support[column] = {
            "minimum": float(values.min()),
            "p01": float(values.quantile(0.01)),
            "median": float(values.median()),
            "p99": float(values.quantile(0.99)),
            "maximum": float(values.max()),
        }

    baseline_abs = (
        predictions["actual_mc_price"] - predictions["baseline_current_vol_bsm_price"]
    ).abs()
    hybrid_abs = (predictions["actual_mc_price"] - predictions["route1_rf_bsm_price"]).abs()
    quantile = 0.90
    uncertainty = {
        "method": "historical absolute-error quantile",
        "quantile": quantile,
        "calibration_scope": "Week 6 sealed chronological test set after model selection",
        "calibration_observations": int(len(predictions)),
        "calibration_date_range": [str(predictions["date"].min()), str(predictions["date"].max())],
        "not_a_confidence_interval": True,
        "baseline_bsm_margin_usd": empirical_margin(baseline_abs, quantile),
        "hybrid_ml_bsm_margin_usd": empirical_margin(hybrid_abs, quantile),
        "baseline_empirical_coverage": float((baseline_abs <= empirical_margin(baseline_abs, quantile)).mean()),
        "hybrid_empirical_coverage": float((hybrid_abs <= empirical_margin(hybrid_abs, quantile)).mean()),
    }
    support = {
        "scope": "train + validation only",
        "observations": int(len(development)),
        "date_range": [development["date"].min().date().isoformat(), development["date"].max().date().isoformat()],
        "model_training_cutoff": development["date"].max().date().isoformat(),
        "features": feature_support,
    }

    aligned_spot = pd.to_numeric(test[week5["spot_column"]], errors="coerce")
    diagnosis = {
        "scope": "Direct Gradient Boosting failure on the Week 6 sealed test set",
        "development_spot_maximum": feature_support[week5["spot_column"]]["maximum"],
        "test_spot_maximum": float(aligned_spot.max()),
        "test_label_range": [float(predictions["actual_mc_price"].min()), float(predictions["actual_mc_price"].max())],
        "test_gbdt_prediction_range": [float(predictions["route2_gbr_price"].min()), float(predictions["route2_gbr_price"].max())],
        "label_spot_correlation": float(predictions["actual_mc_price"].corr(aligned_spot.reset_index(drop=True))),
        "test_metrics": metrics["price_metrics"]["route2_gradient_boosting"],
        "interpretation": (
            "The direct tree ensemble encountered a price-level range shift and plateaued because "
            "regression trees cannot extrapolate beyond learned leaf values. This is a failure of "
            "this end-to-end specification, not evidence that all boosting methods fail."
        ),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / "uncertainty_calibration.json", uncertainty)
    write_json(RESULTS / "model_support.json", support)
    write_json(RESULTS / "boosting_failure_diagnosis.json", diagnosis)
    summary = {
        "status": "complete",
        "week": 8,
        "deliverables": {
            "dual_pricing_tool": "app.py",
            "final_report": "output/pdf/week8_final_report.pdf",
            "demo_video": "output/video/week8_tool_demo.mp4",
            "presentation": "not requested",
        },
        "uncertainty": uncertainty,
        "model_support": {
            "scope": support["scope"],
            "observations": support["observations"],
            "date_range": support["date_range"],
            "model_training_cutoff": support["model_training_cutoff"],
        },
        "boosting_failure": diagnosis,
        "price_label_caveat": "actual_mc_price is a simulated Monte Carlo numerical label, not an observed chooser-option transaction price",
    }
    write_json(RESULTS / "week8_summary.json", summary)
    return summary


if __name__ == "__main__":
    print(build())
