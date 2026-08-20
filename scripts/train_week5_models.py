"""Train and validate the two initial Week 5 machine-learning routes."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from scripts.ml_common import (
        DEFAULT_WEEK5_CONFIG,
        chooser_prices_from_volatility,
        load_json,
        load_labeled_modeling_frame,
        make_route1_model,
        make_route2_model,
        qlike,
        regression_metrics,
        resolve_project_path,
        write_json,
    )
except ModuleNotFoundError:
    from ml_common import (
        DEFAULT_WEEK5_CONFIG,
        chooser_prices_from_volatility,
        load_json,
        load_labeled_modeling_frame,
        make_route1_model,
        make_route2_model,
        qlike,
        regression_metrics,
        resolve_project_path,
        write_json,
    )


def run(config: dict) -> tuple[pd.DataFrame, dict]:
    frame = load_labeled_modeling_frame(config)
    train = frame.loc[frame["split"] == "train"].copy()
    validation = frame.loc[frame["split"] == "validation"].copy()
    features = config["features"]

    route1 = make_route1_model(config["route1"]["parameters"])
    route1.fit(train[features], np.log(train["future_realized_vol_20d"]))
    route1_vol = np.clip(np.exp(route1.predict(validation[features])), 0.01, 2.0)
    route1_price = chooser_prices_from_volatility(validation, route1_vol, config)

    route2_features = [config["spot_column"], *features]
    target_scale = float(config["route2"]["target_scale"])
    route2 = make_route2_model(config["route2"]["parameters"])
    route2.fit(
        train[route2_features],
        np.log(train["actual_mc_price"] / target_scale),
    )
    route2_price = np.maximum(
        np.exp(route2.predict(validation[route2_features])) * target_scale,
        0.0,
    )

    persistence_vol = validation["realized_vol_20d"].to_numpy()
    baseline_price = chooser_prices_from_volatility(validation, persistence_vol, config)
    oracle_price = chooser_prices_from_volatility(
        validation, validation["future_realized_vol_20d"].to_numpy(), config
    )

    predictions = pd.DataFrame(
        {
            "date": validation["date"].dt.date.astype(str),
            "actual_future_volatility": validation["future_realized_vol_20d"],
            "route1_predicted_volatility": route1_vol,
            "actual_mc_price": validation["actual_mc_price"],
            "mc_standard_error": validation["actual_mc_standard_error"],
            "baseline_current_vol_bsm_price": baseline_price,
            "route1_rf_bsm_price": route1_price,
            "route2_gbr_price": route2_price,
            "oracle_future_vol_bsm_price": oracle_price,
        }
    )
    metrics = {
        "scope": "Week 5 validation only; test set remains sealed",
        "train_observations": len(train),
        "validation_observations": len(validation),
        "route1_volatility": {
            **regression_metrics(validation["future_realized_vol_20d"], route1_vol),
            "qlike": qlike(validation["future_realized_vol_20d"], route1_vol),
        },
        "price_metrics": {
            "baseline_current_vol_bsm": regression_metrics(
                validation["actual_mc_price"], baseline_price
            ),
            "route1_random_forest_plus_bsm": regression_metrics(
                validation["actual_mc_price"], route1_price
            ),
            "route2_gradient_boosting": regression_metrics(
                validation["actual_mc_price"], route2_price
            ),
            "oracle_future_vol_bsm_diagnostic": regression_metrics(
                validation["actual_mc_price"], oracle_price
            ),
        },
        "mean_mc_standard_error": float(validation["actual_mc_standard_error"].mean()),
    }

    output = config["outputs"]
    predictions_path = resolve_project_path(output["predictions"])
    models_dir = resolve_project_path(output["models_directory"])
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    write_json(resolve_project_path(output["initial_metrics"]), metrics)
    joblib.dump(route1, models_dir / "route1_random_forest_initial.pkl")
    joblib.dump(route2, models_dir / "route2_gradient_boosting_initial.pkl")
    return predictions, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_WEEK5_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, metrics = run(load_json(args.config))
    print(metrics)


if __name__ == "__main__":
    main()
