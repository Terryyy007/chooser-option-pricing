"""Build the Week 5 dataset and generate daily optimal-choice MC price labels."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

try:
    from scripts.chooser_bsm import (
        ChooserParameters,
        generate_antithetic_shocks,
        simulate_optimal_chooser_from_shocks,
    )
    from scripts.ml_common import (
        DEFAULT_WEEK5_CONFIG,
        PROJECT_ROOT,
        assign_purged_splits,
        build_modeling_frame,
        load_json,
        resolve_project_path,
        split_manifest,
        write_json,
    )
except ModuleNotFoundError:
    from chooser_bsm import (
        ChooserParameters,
        generate_antithetic_shocks,
        simulate_optimal_chooser_from_shocks,
    )
    from ml_common import (
        DEFAULT_WEEK5_CONFIG,
        PROJECT_ROOT,
        assign_purged_splits,
        build_modeling_frame,
        load_json,
        resolve_project_path,
        split_manifest,
        write_json,
    )


def generate_labels(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    settings = config["monte_carlo"]
    contract = config["contract"]
    number_of_paths = int(settings["number_of_paths"])
    seed = int(settings["seed"])
    shocks = generate_antithetic_shocks(number_of_paths, seed)
    rows: list[dict] = []
    for row in frame.itertuples(index=False):
        parameters = ChooserParameters(
            spot=float(getattr(row, config["spot_column"])),
            strike=float(contract["strike"]),
            risk_free_rate=float(getattr(row, config["risk_free_rate_column"]))
            / float(config["risk_free_rate_divisor"]),
            dividend_yield=float(getattr(row, config["dividend_yield_column"])),
            volatility=float(row.future_realized_vol_20d),
            choice_time=float(contract["choice_time"]),
            maturity=float(contract["maturity"]),
        )
        result = simulate_optimal_chooser_from_shocks(parameters, shocks, seed=seed)
        result_dict = asdict(result)
        rows.append(
            {
                "date": row.date,
                "spot": parameters.spot,
                "risk_free_rate": parameters.risk_free_rate,
                "dividend_yield": parameters.dividend_yield,
                "future_realized_vol_20d": parameters.volatility,
                "strike": parameters.strike,
                "choice_time": parameters.choice_time,
                "maturity": parameters.maturity,
                "actual_mc_price": result_dict["price"],
                "actual_mc_standard_error": result_dict["standard_error"],
                "actual_mc_ci95_low": result_dict["confidence_interval_95"][0],
                "actual_mc_ci95_high": result_dict["confidence_interval_95"][1],
                "call_choice_fraction": result_dict["call_choice_fraction"],
                "number_of_paths": result_dict["number_of_paths"],
                "seed": result_dict["seed"],
            }
        )
    return pd.DataFrame(rows)


def run(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_frame = assign_purged_splits(build_modeling_frame(config), config)
    labels = generate_labels(feature_frame, config)
    modeling = feature_frame.merge(labels, on=["date", "future_realized_vol_20d"], how="inner")

    labels_path = resolve_project_path(config["mc_labels_path"])
    dataset_path = resolve_project_path(config["model_dataset_path"])
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(labels_path, index=False)
    modeling.to_csv(dataset_path, index=False)

    outputs = config["outputs"]
    write_json(resolve_project_path(outputs["split_manifest"]), split_manifest(modeling, config))
    write_json(
        resolve_project_path(outputs["dataset_manifest"]),
        {
            "source": config["input_path"],
            "model_dataset": config["model_dataset_path"],
            "mc_labels": config["mc_labels_path"],
            "observations": len(modeling),
            "date_range": [
                modeling["date"].min().date().isoformat(),
                modeling["date"].max().date().isoformat(),
            ],
            "week2_feature_count": len(config["features"]),
            "week2_features": config["features"],
            "spot_state_column": config["spot_column"],
            "volatility_target": "annualized realized volatility from t+1 through t+20",
            "price_label": "optimal-choice antithetic Monte Carlo mean",
            "monte_carlo": config["monte_carlo"],
            "mean_mc_standard_error": float(modeling["actual_mc_standard_error"].mean()),
            "max_mc_standard_error": float(modeling["actual_mc_standard_error"].max()),
        },
    )
    return modeling, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_WEEK5_CONFIG)
    parser.add_argument("--paths", type=int, help="Override MC paths for a smoke test or rerun")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_json(args.config)
    if args.paths is not None:
        config["monte_carlo"]["number_of_paths"] = args.paths
    modeling, _ = run(config)
    print(
        f"Generated {len(modeling)} daily MC labels at "
        f"{PROJECT_ROOT / config['model_dataset_path']}"
    )


if __name__ == "__main__":
    main()
