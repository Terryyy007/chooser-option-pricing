"""Run Week 7 Route 1 sensitivity and historical worst-case analysis."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scripts.chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from scripts.ml_common import (
        PROJECT_ROOT,
        chooser_prices_from_volatility,
        load_json,
        make_route1_model,
        qlike,
        regression_metrics,
        resolve_project_path,
        write_json,
    )
except ModuleNotFoundError:
    from chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from ml_common import (
        PROJECT_ROOT,
        chooser_prices_from_volatility,
        load_json,
        make_route1_model,
        qlike,
        regression_metrics,
        resolve_project_path,
        write_json,
    )


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week7_analysis.json"


def predict_route1(model, feature_row: pd.DataFrame, contract: ChooserParameters) -> tuple[float, float]:
    """Return Route 1 predicted volatility and resulting fixed-contract price."""
    predicted_volatility = float(np.clip(np.exp(model.predict(feature_row)[0]), 0.01, 2.0))
    price = simple_chooser_closed_form(replace(contract, volatility=predicted_volatility))
    return predicted_volatility, price


def build_baseline(development: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Use development-only medians so the sealed test never defines sensitivity scenarios."""
    return development[features].median(numeric_only=True).to_frame().T[features]


def sensitivity_analysis(
    model,
    development: pd.DataFrame,
    features: list[str],
    contract: ChooserParameters,
    quantiles: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = build_baseline(development, features)
    base_vol, base_price = predict_route1(model, baseline, contract)
    rows: list[dict] = []
    for feature in features:
        series = pd.to_numeric(development[feature], errors="coerce").dropna()
        seen: set[float] = set()
        for quantile in quantiles:
            value = float(series.quantile(quantile))
            if value in seen:
                continue
            seen.add(value)
            scenario = baseline.copy()
            scenario.loc[scenario.index[0], feature] = value
            predicted_vol, price = predict_route1(model, scenario, contract)
            rows.append(
                {
                    "feature": feature,
                    "quantile": float(quantile),
                    "feature_value": value,
                    "baseline_feature_value": float(baseline.iloc[0][feature]),
                    "predicted_volatility": predicted_vol,
                    "volatility_change": predicted_vol - base_vol,
                    "option_price": price,
                    "price_change": price - base_price,
                    "price_change_pct": (price / base_price - 1.0) * 100.0,
                }
            )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby("feature", as_index=False)
        .agg(
            minimum_option_price=("option_price", "min"),
            maximum_option_price=("option_price", "max"),
            price_range=("option_price", lambda values: float(values.max() - values.min())),
            maximum_absolute_price_change=("price_change", lambda values: float(np.abs(values).max())),
            maximum_absolute_price_change_pct=("price_change_pct", lambda values: float(np.abs(values).max())),
        )
        .sort_values("maximum_absolute_price_change", ascending=False)
    )
    return detail, summary


def _assign_event_ids(mask: pd.Series, positions: pd.Series, prefix: str, maximum_gap: int) -> pd.Series:
    """Assign stable IDs to flagged rows, merging flags within the configured trading-day gap."""
    result = pd.Series(pd.NA, index=mask.index, dtype="string")
    hit_indices = list(mask.index[mask])
    event_number = 0
    previous_position: int | None = None
    for index in hit_indices:
        position = int(positions.loc[index])
        if previous_position is None or position - previous_position > maximum_gap:
            event_number += 1
        result.loc[index] = f"{prefix}{event_number:03d}"
        previous_position = position
    return result


def identify_worst_case_dates(frame: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Filter genuine historical volatility and rate-spike dates without future information."""
    work = frame.sort_values("date").reset_index(drop=True).copy()
    work["row_position"] = np.arange(len(work), dtype=int)
    rate_window = int(rules["rate_lookback_trading_days"])
    rolling_low = work["treasury_1y"].rolling(rate_window, min_periods=rate_window).min()
    work["rate_rise_from_rolling_low_pp"] = work["treasury_1y"] - rolling_low
    work["is_volatility_spike"] = work["vix_change_5d"] >= float(rules["volatility_spike_5d_threshold"])
    work["is_rate_spike"] = work["rate_rise_from_rolling_low_pp"] >= float(rules["rate_spike_percentage_points"])
    work["volatility_event_id"] = _assign_event_ids(
        work["is_volatility_spike"], work["row_position"], "V", int(rules["volatility_event_merge_gap_trading_days"])
    )
    work["rate_event_id"] = _assign_event_ids(work["is_rate_spike"], work["row_position"], "R", 1)
    work["event_type"] = np.select(
        [work["is_volatility_spike"] & work["is_rate_spike"], work["is_volatility_spike"], work["is_rate_spike"]],
        ["volatility_and_rate_spike", "volatility_spike", "rate_spike"],
        default="",
    )
    return work.loc[work["is_volatility_spike"] | work["is_rate_spike"]].copy()


def build_walk_forward_windows(
    frame: pd.DataFrame, events: pd.DataFrame, purge_gap: int, minimum_training_observations: int
) -> pd.DataFrame:
    """Create one leakage-safe expanding training window for each event month."""
    rows: list[dict] = []
    for month, group in events.groupby(events["date"].dt.to_period("M"), sort=True):
        first_position = int(group["row_position"].min())
        training_stop = max(0, first_position - int(purge_gap))
        training = frame.iloc[:training_stop]
        eligible = len(training) >= int(minimum_training_observations)
        rows.append(
            {
                "evaluation_month": str(month),
                "first_event_position": first_position,
                "training_stop_exclusive": training_stop,
                "training_observations": len(training),
                "training_cutoff_date": training["date"].max() if not training.empty else pd.NaT,
                "eligible": eligible,
                "exclusion_reason": "" if eligible else "fewer_than_minimum_training_observations",
            }
        )
    return pd.DataFrame(rows)


def _route1_parameters(week5: dict, week6_metrics: dict) -> dict:
    parameters = dict(week5["route1"]["parameters"])
    for name, value in week6_metrics["route1_best_parameters"].items():
        parameters[name.removeprefix("model__")] = value
    return parameters


def walk_forward_worst_case(
    frame: pd.DataFrame,
    events: pd.DataFrame,
    features: list[str],
    model_parameters: dict,
    week5_config: dict,
    settings: dict,
    model_factory: Callable[[dict], object] = make_route1_model,
) -> pd.DataFrame:
    """Evaluate Route 1 and current-vol BSM on historical events with monthly refits."""
    ordered = frame.sort_values("date").reset_index(drop=True).copy()
    event_rows = events.sort_values("date").copy()
    windows = build_walk_forward_windows(
        ordered, event_rows, int(settings["purge_gap_trading_days"]), int(settings["minimum_training_observations"])
    )
    metadata_columns = [
        "date", "event_type", "is_volatility_spike", "is_rate_spike", "volatility_event_id", "rate_event_id",
        "vix_close", "vix_change_5d", "treasury_1y", "rate_rise_from_rolling_low_pp", "row_position",
    ]
    results: list[pd.DataFrame] = []
    for window in windows.to_dict("records"):
        month_events = event_rows.loc[event_rows["date"].dt.to_period("M").astype(str) == window["evaluation_month"]].copy()
        result = month_events[metadata_columns].copy()
        result["evaluation_month"] = window["evaluation_month"]
        result["training_cutoff_date"] = window["training_cutoff_date"]
        result["training_observations"] = int(window["training_observations"])
        result["evaluation_status"] = "evaluated" if window["eligible"] else "excluded"
        result["exclusion_reason"] = window["exclusion_reason"]
        if window["eligible"]:
            training = ordered.iloc[: int(window["training_stop_exclusive"])]
            model = model_factory(model_parameters)
            model.fit(training[features], np.log(training["future_realized_vol_20d"]))
            route1_volatility = np.clip(np.exp(model.predict(month_events[features])), 0.01, 2.0)
            baseline_volatility = month_events["realized_vol_20d"].to_numpy(dtype=float)
            route1_price = chooser_prices_from_volatility(month_events, route1_volatility, week5_config)
            baseline_price = chooser_prices_from_volatility(month_events, baseline_volatility, week5_config)
            actual_volatility = month_events["future_realized_vol_20d"].to_numpy(dtype=float)
            actual_price = month_events["actual_mc_price"].to_numpy(dtype=float)
            result["actual_future_volatility"] = actual_volatility
            result["route1_predicted_volatility"] = route1_volatility
            result["current_realized_volatility"] = baseline_volatility
            result["actual_mc_price"] = actual_price
            result["mc_standard_error"] = month_events["actual_mc_standard_error"].to_numpy(dtype=float)
            result["route1_rf_bsm_price"] = route1_price
            result["baseline_current_vol_bsm_price"] = baseline_price
            result["route1_volatility_error"] = route1_volatility - actual_volatility
            result["baseline_volatility_error"] = baseline_volatility - actual_volatility
            result["route1_absolute_volatility_error"] = np.abs(result["route1_volatility_error"])
            result["baseline_absolute_volatility_error"] = np.abs(result["baseline_volatility_error"])
            result["route1_price_error"] = route1_price - actual_price
            result["baseline_price_error"] = baseline_price - actual_price
            result["route1_absolute_price_error"] = np.abs(result["route1_price_error"])
            result["baseline_absolute_price_error"] = np.abs(result["baseline_price_error"])
        results.append(result)
    output = pd.concat(results, ignore_index=True).sort_values("date").reset_index(drop=True)
    return output.drop(columns=["row_position"])


def _safe_improvement(baseline: float, route1: float) -> float:
    return float((baseline - route1) / baseline * 100.0) if baseline != 0 else float("nan")


def _regression_metrics_allow_single(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if len(actual) >= 2:
        return regression_metrics(actual, predicted)
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())), "r2": float("nan")}


def summarize_worst_case(analysis: pd.DataFrame) -> pd.DataFrame:
    """Summarize evaluated worst-case performance overall and by event class."""
    evaluated = analysis.loc[analysis["evaluation_status"] == "evaluated"].copy()
    groups = {
        "all_worst_case_dates": evaluated,
        "volatility_spike": evaluated.loc[evaluated["is_volatility_spike"]],
        "rate_spike": evaluated.loc[evaluated["is_rate_spike"]],
    }
    rows: list[dict] = []
    for group_name, group in groups.items():
        if group.empty:
            continue
        actual_vol = group["actual_future_volatility"].to_numpy(dtype=float)
        route1_vol = group["route1_predicted_volatility"].to_numpy(dtype=float)
        baseline_vol = group["current_realized_volatility"].to_numpy(dtype=float)
        actual_price = group["actual_mc_price"].to_numpy(dtype=float)
        route1_price = group["route1_rf_bsm_price"].to_numpy(dtype=float)
        baseline_price = group["baseline_current_vol_bsm_price"].to_numpy(dtype=float)
        route1_vol_metrics = _regression_metrics_allow_single(actual_vol, route1_vol)
        baseline_vol_metrics = _regression_metrics_allow_single(actual_vol, baseline_vol)
        route1_price_metrics = _regression_metrics_allow_single(actual_price, route1_price)
        baseline_price_metrics = _regression_metrics_allow_single(actual_price, baseline_price)
        event_ids = set(group["volatility_event_id"].dropna().astype(str)) | set(group["rate_event_id"].dropna().astype(str))
        rows.append(
            {
                "group": group_name,
                "observations": len(group),
                "events": len(event_ids),
                "start_date": group["date"].min().date().isoformat(),
                "end_date": group["date"].max().date().isoformat(),
                "route1_volatility_mae": route1_vol_metrics["mae"],
                "baseline_volatility_mae": baseline_vol_metrics["mae"],
                "route1_volatility_rmse": route1_vol_metrics["rmse"],
                "baseline_volatility_rmse": baseline_vol_metrics["rmse"],
                "route1_volatility_qlike": qlike(actual_vol, route1_vol),
                "baseline_volatility_qlike": qlike(actual_vol, baseline_vol),
                "route1_price_mae": route1_price_metrics["mae"],
                "baseline_price_mae": baseline_price_metrics["mae"],
                "route1_price_rmse": route1_price_metrics["rmse"],
                "baseline_price_rmse": baseline_price_metrics["rmse"],
                "route1_price_r2": route1_price_metrics["r2"] if len(group) >= 2 else float("nan"),
                "baseline_price_r2": baseline_price_metrics["r2"] if len(group) >= 2 else float("nan"),
                "route1_price_mae_improvement_pct": _safe_improvement(baseline_price_metrics["mae"], route1_price_metrics["mae"]),
                "route1_price_rmse_improvement_pct": _safe_improvement(baseline_price_metrics["rmse"], route1_price_metrics["rmse"]),
            }
        )
    return pd.DataFrame(rows)


def _event_ranges(analysis: pd.DataFrame, id_column: str) -> list[dict]:
    rows: list[dict] = []
    for event_id, group in analysis.dropna(subset=[id_column]).groupby(id_column, sort=True):
        rows.append({
            "event_id": str(event_id),
            "start_date": group["date"].min().date().isoformat(),
            "end_date": group["date"].max().date().isoformat(),
            "observations": len(group),
        })
    return rows


def _save_plots(detail: pd.DataFrame, summary: pd.DataFrame, worst_case: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ranked = summary.head(12).sort_values("maximum_absolute_price_change")
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(ranked["feature"], ranked["maximum_absolute_price_change"], color="#3569a8")
    axis.set_xlabel("Maximum absolute option-price change (USD)")
    axis.set_title("Route 1 one-at-a-time sensitivity (development P10-P90)")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "sensitivity_ranking.png", dpi=180)
    plt.close(fig)

    top_features = summary.head(9)["feature"].tolist()
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for axis, feature in zip(axes.flat, top_features):
        group = detail.loc[detail["feature"] == feature].sort_values("feature_value")
        axis.plot(group["feature_value"], group["option_price"], marker="o")
        axis.set_title(feature)
        axis.set_xlabel("Feature value")
        axis.set_ylabel("Option price (USD)")
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(top_features):]:
        axis.axis("off")
    fig.suptitle("Route 1 sensitivity curves - fixed paper contract", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_dir / "sensitivity_curves_top9.png", dpi=180)
    plt.close(fig)

    evaluated = worst_case.loc[worst_case["evaluation_status"] == "evaluated"].copy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for axis, (label, mask) in zip(axes, [
        ("Historical volatility-spike dates", evaluated["is_volatility_spike"]),
        ("Historical rate-spike dates", evaluated["is_rate_spike"]),
    ]):
        group = evaluated.loc[mask].sort_values("date")
        axis.plot(group["date"], group["actual_mc_price"], label="MC price label", color="black", linewidth=2)
        axis.plot(group["date"], group["route1_rf_bsm_price"], label="Route 1 RF + BSM", color="#2f75b5")
        axis.plot(group["date"], group["baseline_current_vol_bsm_price"], label="Current-vol BSM", color="#c55a11", alpha=0.85)
        axis.set_title(label)
        axis.set_ylabel("Chooser price (USD)")
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[-1].set_xlabel("Historical event date")
    fig.suptitle("Walk-forward performance on historical worst-case dates", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_dir / "worst_case_performance.png", dpi=180)
    plt.close(fig)


def run(config: dict) -> dict:
    week3 = load_json(resolve_project_path(config["week3_config_path"]))
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    week6 = load_json(resolve_project_path(config["week6_config_path"]))
    frame = pd.read_csv(resolve_project_path(week5["model_dataset_path"]), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    development = frame.loc[frame["split"].isin(["train", "validation"])].copy()
    features = list(week5["features"])
    model_path = resolve_project_path(week6["outputs"]["models_directory"]) / "route1_random_forest_final.pkl"
    sensitivity_model = joblib.load(model_path)
    contract = ChooserParameters(**week3["parameters"])
    detail, sensitivity_summary = sensitivity_analysis(
        sensitivity_model, development, features, contract, [float(q) for q in config["sensitivity_quantiles"]]
    )

    week6_metrics = load_json(resolve_project_path(week6["outputs"]["comparative_metrics"]))
    events = identify_worst_case_dates(frame, config["worst_case"])
    worst_case = walk_forward_worst_case(
        frame, events, features, _route1_parameters(week5, week6_metrics), week5, config["worst_case"]
    )
    worst_case_summary = summarize_worst_case(worst_case)

    outputs = config["outputs"]
    for data, key in [
        (detail, "sensitivity_csv"),
        (sensitivity_summary, "sensitivity_summary_csv"),
        (worst_case, "worst_case_csv"),
        (worst_case_summary, "worst_case_summary_csv"),
    ]:
        path = resolve_project_path(outputs[key])
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
    _save_plots(detail, sensitivity_summary, worst_case, resolve_project_path(outputs["plots_directory"]))

    baseline = build_baseline(development, features)
    base_vol, base_price = predict_route1(sensitivity_model, baseline, contract)
    rules = config["worst_case"]
    summary = {
        "status": "complete",
        "analysis_scope": "Week 6 selected Route 1 sensitivity plus leakage-safe historical worst-case evaluation",
        "sensitivity_model": "saved Week 6 final Route 1 model -> predicted volatility -> fixed-contract BSM simple chooser",
        "worst_case_model": "Week 6 selected Route 1 structure and tuned hyperparameters, expanding monthly walk-forward refits",
        "contract_parameters_fixed_to_paper_for_sensitivity_only": asdict(contract),
        "sensitivity_baseline_features": "median of train + validation only",
        "sensitivity_method": "one feature at a time at development-set P10/P25/P50/P75/P90",
        "features_tested": features,
        "base_predicted_volatility": base_vol,
        "base_option_price": base_price,
        "worst_case_rules": {
            "volatility_spike": f"vix_change_5d >= {float(rules['volatility_spike_5d_threshold']):.2f}",
            "rate_spike": f"treasury_1y minus trailing {int(rules['rate_lookback_trading_days'])}-trading-day low >= {float(rules['rate_spike_percentage_points']):.2f} percentage points",
            "volatility_event_merge_gap_trading_days": int(rules["volatility_event_merge_gap_trading_days"]),
        },
        "walk_forward": {
            "refit_frequency": "monthly for months containing an event",
            "purge_gap_trading_days": int(rules["purge_gap_trading_days"]),
            "minimum_training_observations": int(rules["minimum_training_observations"]),
            "eligible_dates": int((worst_case["evaluation_status"] == "evaluated").sum()),
            "excluded_dates": int((worst_case["evaluation_status"] == "excluded").sum()),
        },
        "volatility_event_ranges": _event_ranges(worst_case, "volatility_event_id"),
        "rate_event_ranges": _event_ranges(worst_case, "rate_event_id"),
        "worst_case_performance": worst_case_summary.to_dict("records"),
        "price_label_caveat": "actual_mc_price is the project's Monte Carlo simulation label, not an observed market transaction price",
        "most_price_sensitive_features": sensitivity_summary.head(10).to_dict("records"),
    }
    write_json(resolve_project_path(outputs["summary_json"]), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    print(run(load_json(args.config)))


if __name__ == "__main__":
    main()
