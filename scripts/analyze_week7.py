"""Measure how Week 6 Route 1 prices respond to input and joint market shocks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scripts.chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from scripts.ml_common import PROJECT_ROOT, load_json, resolve_project_path, write_json
except ModuleNotFoundError:
    from chooser_bsm import ChooserParameters, simple_chooser_closed_form
    from ml_common import PROJECT_ROOT, load_json, resolve_project_path, write_json


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week7_analysis.json"


def predict_route1(model, feature_row: pd.DataFrame, contract: ChooserParameters) -> tuple[float, float]:
    """Return Route 1 predicted volatility and resulting fixed-contract price."""
    predicted_volatility = float(np.clip(np.exp(model.predict(feature_row)[0]), 0.01, 2.0))
    price = simple_chooser_closed_form(replace(contract, volatility=predicted_volatility))
    return predicted_volatility, price


def build_baseline(development: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Use development-only medians so the sealed test never defines a scenario."""
    return development[features].median(numeric_only=True).to_frame().T[features]


def sensitivity_analysis(model, development: pd.DataFrame, features: list[str], contract: ChooserParameters, quantiles: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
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
            rows.append({
                "feature": feature,
                "quantile": float(quantile),
                "feature_value": value,
                "baseline_feature_value": float(baseline.iloc[0][feature]),
                "predicted_volatility": predicted_vol,
                "volatility_change": predicted_vol - base_vol,
                "option_price": price,
                "price_change": price - base_price,
                "price_change_pct": (price / base_price - 1.0) * 100.0,
            })
    detail = pd.DataFrame(rows)
    summary = detail.groupby("feature", as_index=False).agg(
        minimum_option_price=("option_price", "min"),
        maximum_option_price=("option_price", "max"),
        price_range=("option_price", lambda values: float(values.max() - values.min())),
        maximum_absolute_price_change=("price_change", lambda values: float(np.abs(values).max())),
        maximum_absolute_price_change_pct=("price_change_pct", lambda values: float(np.abs(values).max())),
    ).sort_values("maximum_absolute_price_change", ascending=False)
    return detail, summary


def joint_stress_test(model, baseline: pd.DataFrame, contract: ChooserParameters, stress: dict) -> pd.DataFrame:
    """Apply the PDF volatility spike and rate hike jointly, not one at a time."""
    stressed = baseline.copy()
    multiplier = float(stress["volatility_multiplier"])
    for feature in stress["volatility_features"]:
        stressed.loc[stressed.index[0], feature] *= multiplier
    rate_shift_decimal = float(stress["rate_hike_basis_points"]) / 10_000.0
    # Treasury features use percentage points, e.g. 4.25, so 200 bp is +2.0.
    rate_shift_feature_units = rate_shift_decimal * 100.0
    for feature in stress["rate_level_features"]:
        stressed.loc[stressed.index[0], feature] += rate_shift_feature_units
    base_vol, base_price = predict_route1(model, baseline, contract)
    stressed_contract = replace(contract, risk_free_rate=contract.risk_free_rate + rate_shift_decimal)
    stressed_vol, stressed_price = predict_route1(model, stressed, stressed_contract)
    return pd.DataFrame([
        {"scenario": "paper_parameter_baseline", "volatility_multiplier": 1.0, "rate_hike_basis_points": 0, "pricing_rate": contract.risk_free_rate, "predicted_volatility": base_vol, "option_price": base_price, "price_change": 0.0, "price_change_pct": 0.0},
        {"scenario": "joint_volatility_spike_and_rate_hike", "volatility_multiplier": multiplier, "rate_hike_basis_points": int(stress["rate_hike_basis_points"]), "pricing_rate": stressed_contract.risk_free_rate, "predicted_volatility": stressed_vol, "option_price": stressed_price, "price_change": stressed_price - base_price, "price_change_pct": (stressed_price / base_price - 1.0) * 100.0},
    ])


def _save_plots(detail: pd.DataFrame, summary: pd.DataFrame, stress: pd.DataFrame, output_dir: Path) -> None:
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

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.bar(stress["scenario"], stress["option_price"], color=["#777777", "#c44e52"])
    axis.set_ylabel("Option price (USD)")
    axis.set_title("Joint stress: +50% volatility inputs and +200 bp rates")
    axis.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(output_dir / "joint_stress_test.png", dpi=180)
    plt.close(fig)


def run(config: dict) -> dict:
    week3 = load_json(resolve_project_path(config["week3_config_path"]))
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    week6 = load_json(resolve_project_path(config["week6_config_path"]))
    frame = pd.read_csv(resolve_project_path(week5["model_dataset_path"]), parse_dates=["date"])
    development = frame.loc[frame["split"].isin(["train", "validation"])].copy()
    features = list(week5["features"])
    model_path = resolve_project_path(week6["outputs"]["models_directory"]) / "route1_random_forest_final.pkl"
    model = joblib.load(model_path)
    contract = ChooserParameters(**week3["parameters"])
    baseline = build_baseline(development, features)
    detail, sensitivity_summary = sensitivity_analysis(model, development, features, contract, [float(q) for q in config["sensitivity_quantiles"]])
    stress = joint_stress_test(model, baseline, contract, config["stress_test"])
    outputs = config["outputs"]
    for data, key in [(detail, "sensitivity_csv"), (sensitivity_summary, "sensitivity_summary_csv"), (stress, "stress_csv")]:
        path = resolve_project_path(outputs[key])
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
    _save_plots(detail, sensitivity_summary, stress, resolve_project_path(outputs["plots_directory"]))
    base, stressed = stress.iloc[0], stress.iloc[1]
    summary = {
        "status": "complete",
        "analysis_scope": "Week 6 selected Route 1 input-impact analysis; not model-accuracy evaluation",
        "model": "route1_random_forest_final.pkl -> predicted volatility -> BSM simple chooser",
        "contract_parameters_fixed_to_paper": asdict(contract),
        "baseline_features": "median of train + validation only",
        "sensitivity_method": "one feature at a time at development-set P10/P25/P50/P75/P90",
        "features_tested": features,
        "base_predicted_volatility": float(base["predicted_volatility"]),
        "base_option_price": float(base["option_price"]),
        "joint_stress": {"volatility_input_multiplier": float(stressed["volatility_multiplier"]), "rate_hike_basis_points": int(stressed["rate_hike_basis_points"]), "predicted_volatility": float(stressed["predicted_volatility"]), "option_price": float(stressed["option_price"]), "price_change": float(stressed["price_change"]), "price_change_pct": float(stressed["price_change_pct"])},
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
