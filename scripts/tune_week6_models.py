"""Tune, refit, and evaluate the final Week 6 chooser-pricing models."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

try:
    from scripts.ml_common import (
        PROJECT_ROOT,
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
        PROJECT_ROOT,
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


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week6_tuning.json"


def _search(
    estimator,
    parameters: dict,
    n_iter: int,
    x: pd.DataFrame,
    y: pd.Series,
    cv: TimeSeriesSplit,
    random_state: int,
) -> RandomizedSearchCV:
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameters,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        refit=True,
        random_state=random_state,
        n_jobs=1,
        return_train_score=True,
    )
    search.fit(x, y)
    return search


def _regime_metrics(
    test: pd.DataFrame,
    predictions: pd.DataFrame,
    train: pd.DataFrame,
) -> dict:
    vix_threshold = float(train["vix_close"].quantile(0.8))
    vol_threshold = float(train["realized_vol_20d"].quantile(0.8))
    work = test[["date", "vix_close", "realized_vol_20d", "jpm_has_news"]].copy()
    work["date"] = work["date"].dt.date.astype(str)
    work["volatility_regime"] = np.where(work["vix_close"] >= vix_threshold, "high", "normal")
    work["realized_volatility_regime"] = np.where(
        work["realized_vol_20d"] >= vol_threshold, "high", "normal"
    )
    work["news_regime"] = np.where(work["jpm_has_news"] == 1, "news", "no_news")
    work = work.merge(predictions, on="date", how="inner")
    model_columns = [
        "baseline_current_vol_bsm_price",
        "route1_rf_bsm_price",
        "route2_gbr_price",
    ]
    report: dict = {
        "thresholds_from_training_only": {
            "vix_80th_percentile": vix_threshold,
            "realized_vol_20d_80th_percentile": vol_threshold,
        }
    }
    for regime_column in ["volatility_regime", "realized_volatility_regime", "news_regime"]:
        report[regime_column] = {}
        for name, group in work.groupby(regime_column):
            report[regime_column][str(name)] = {
                "observations": len(group),
                **{
                    model: regression_metrics(group["actual_mc_price"], group[model])
                    for model in model_columns
                },
            }
    return report


def _save_prediction_plots(predictions: pd.DataFrame, output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(predictions["date"])
    fig, axis = plt.subplots(figsize=(12, 6))
    axis.plot(dates, predictions["actual_mc_price"], label="MC label", color="black", linewidth=2)
    axis.plot(dates, predictions["baseline_current_vol_bsm_price"], label="Current-vol BSM", alpha=0.75)
    axis.plot(dates, predictions["route1_rf_bsm_price"], label="RF volatility + BSM", alpha=0.8)
    axis.plot(dates, predictions["route2_gbr_price"], label="Direct GBR", alpha=0.8)
    axis.set_title("Week 6 out-of-sample chooser prices")
    axis.set_xlabel("Date")
    axis.set_ylabel("Price (USD)")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_directory / "test_price_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, column, title in [
        (axes[0], "route1_rf_bsm_price", "Route 1: RF volatility + BSM"),
        (axes[1], "route2_gbr_price", "Route 2: direct gradient boosting"),
    ]:
        axis.scatter(predictions["actual_mc_price"], predictions[column], s=18, alpha=0.7)
        low = min(predictions["actual_mc_price"].min(), predictions[column].min())
        high = max(predictions["actual_mc_price"].max(), predictions[column].max())
        axis.plot([low, high], [low, high], linestyle="--", color="black")
        axis.set_title(title)
        axis.set_xlabel("MC label")
        axis.set_ylabel("Predicted price")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_directory / "test_actual_vs_predicted.png", dpi=180)
    plt.close(fig)


def run(config: dict) -> tuple[pd.DataFrame, dict]:
    week5_config = load_json(resolve_project_path(config["week5_config_path"]))
    frame = load_labeled_modeling_frame(week5_config)
    train = frame.loc[frame["split"] == "train"].copy()
    validation = frame.loc[frame["split"] == "validation"].copy()
    test = frame.loc[frame["split"] == "test"].copy()
    development = pd.concat([train, validation]).sort_values("date")
    features = week5_config["features"]
    route2_features = [week5_config["spot_column"], *features]
    random_state = int(config["random_state"])
    cv = TimeSeriesSplit(
        n_splits=int(config["time_series_cv"]["n_splits"]),
        gap=int(config["time_series_cv"]["gap"]),
    )

    route1_search = _search(
        make_route1_model(week5_config["route1"]["parameters"]),
        config["route1_search"]["parameters"],
        int(config["route1_search"]["n_iter"]),
        train[features],
        np.log(train["future_realized_vol_20d"]),
        cv,
        random_state,
    )
    target_scale = float(week5_config["route2"]["target_scale"])
    route2_search = _search(
        make_route2_model(week5_config["route2"]["parameters"]),
        config["route2_search"]["parameters"],
        int(config["route2_search"]["n_iter"]),
        train[route2_features],
        np.log(train["actual_mc_price"] / target_scale),
        cv,
        random_state,
    )

    route1 = clone(route1_search.best_estimator_).fit(
        development[features], np.log(development["future_realized_vol_20d"])
    )
    route2 = clone(route2_search.best_estimator_).fit(
        development[route2_features],
        np.log(development["actual_mc_price"] / target_scale),
    )

    route1_vol = np.clip(np.exp(route1.predict(test[features])), 0.01, 2.0)
    route1_price = chooser_prices_from_volatility(test, route1_vol, week5_config)
    route2_price = np.maximum(
        np.exp(route2.predict(test[route2_features])) * target_scale,
        0.0,
    )
    baseline_price = chooser_prices_from_volatility(
        test, test["realized_vol_20d"].to_numpy(), week5_config
    )
    oracle_price = chooser_prices_from_volatility(
        test, test["future_realized_vol_20d"].to_numpy(), week5_config
    )

    predictions = pd.DataFrame(
        {
            "date": test["date"].dt.date.astype(str),
            "actual_future_volatility": test["future_realized_vol_20d"].to_numpy(),
            "route1_predicted_volatility": route1_vol,
            "actual_mc_price": test["actual_mc_price"].to_numpy(),
            "mc_standard_error": test["actual_mc_standard_error"].to_numpy(),
            "baseline_current_vol_bsm_price": baseline_price,
            "route1_rf_bsm_price": route1_price,
            "route2_gbr_price": route2_price,
            "oracle_future_vol_bsm_price": oracle_price,
        }
    )
    actual = predictions["actual_mc_price"]
    metrics = {
        "evaluation_scope": "sealed chronological test set",
        "train_observations": len(train),
        "validation_observations": len(validation),
        "refit_observations": len(development),
        "test_observations": len(test),
        "test_date_range": [predictions["date"].min(), predictions["date"].max()],
        "route1_best_parameters": route1_search.best_params_,
        "route2_best_parameters": route2_search.best_params_,
        "route1_volatility": {
            **regression_metrics(predictions["actual_future_volatility"], route1_vol),
            "qlike": qlike(predictions["actual_future_volatility"], route1_vol),
        },
        "price_metrics": {
            "baseline_current_vol_bsm": regression_metrics(actual, baseline_price),
            "route1_random_forest_plus_bsm": regression_metrics(actual, route1_price),
            "route2_gradient_boosting": regression_metrics(actual, route2_price),
            "oracle_future_vol_bsm_diagnostic": regression_metrics(actual, oracle_price),
        },
        "mean_mc_standard_error": float(predictions["mc_standard_error"].mean()),
        "interpretation": (
            "The oracle uses the realized future volatility and is diagnostic only. "
            "All deployable models use information available on the valuation date."
        ),
    }

    output = config["outputs"]
    models_dir = resolve_project_path(output["models_directory"])
    plots_dir = resolve_project_path(output["plots_directory"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(route1, models_dir / "route1_random_forest_final.pkl")
    joblib.dump(route2, models_dir / "route2_gradient_boosting_final.pkl")
    predictions_path = resolve_project_path(output["test_predictions"])
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    write_json(resolve_project_path(output["comparative_metrics"]), metrics)
    regime_report = _regime_metrics(test, predictions, train)
    write_json(resolve_project_path(output["regime_metrics"]), regime_report)
    _save_prediction_plots(predictions, plots_dir)

    tuning_frames = []
    for route_name, search in [("route1", route1_search), ("route2", route2_search)]:
        result = pd.DataFrame(search.cv_results_)
        result.insert(0, "route", route_name)
        tuning_frames.append(result)
    tuning = pd.concat(tuning_frames, ignore_index=True)
    tuning.to_csv(resolve_project_path(output["tuning_results"]), index=False)
    return predictions, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, metrics = run(load_json(args.config))
    print(metrics)


if __name__ == "__main__":
    main()
