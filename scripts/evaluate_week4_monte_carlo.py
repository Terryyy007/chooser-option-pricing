"""Week 4 evaluation using supervisor-approved Monte Carlo reference prices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts.chooser_bsm import (
        ChooserParameters,
        load_week3_config,
        simulate_optimal_chooser,
        simulate_paper_chooser,
    )
    from scripts.evaluate_week4_baseline import error_metrics
except ModuleNotFoundError:
    from chooser_bsm import (
        ChooserParameters,
        load_week3_config,
        simulate_optimal_chooser,
        simulate_paper_chooser,
    )
    from evaluate_week4_baseline import error_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week4_baseline.json"
DEFAULT_ROWS_PATH = PROJECT_ROOT / "week 4 results" / "monte_carlo_evaluation.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "week 4 results" / "week4_monte_carlo_metrics.json"


def select_evaluation_rows(
    frame: pd.DataFrame, settings: dict[str, Any], date_column: str
) -> pd.DataFrame:
    """Select approximately monthly rows and force inclusion of anchor dates."""
    work = frame.copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna(subset=[date_column]).sort_values(date_column)
    eligible = work.loc[
        work[date_column].between(
            pd.Timestamp(settings["start_date"]), pd.Timestamp(settings["end_date"])
        )
    ]
    step = int(settings["sample_every_n_trading_days"])
    selected = eligible.iloc[::step].copy()
    anchors = work.loc[
        work[date_column].isin(pd.to_datetime(settings.get("include_dates", [])))
    ]
    return (
        pd.concat([selected, anchors])
        .drop_duplicates(subset=[date_column])
        .sort_values(date_column)
        .reset_index(drop=True)
    )


def evaluate_parameter_set(
    parameters: ChooserParameters,
    settings: dict[str, Any],
    seed_offset: int = 0,
) -> dict[str, float]:
    """Compare the Week 3 paper-rule estimate with a high-path MC reference."""
    prediction = simulate_paper_chooser(
        parameters,
        number_of_paths=int(settings["prediction_paths"]),
        seed=int(settings["prediction_seed"]) + seed_offset,
        antithetic=bool(settings["prediction_antithetic"]),
    )
    actual = simulate_optimal_chooser(
        parameters,
        number_of_paths=int(settings["actual_paths"]),
        seed=int(settings["actual_seed"]) + seed_offset,
        antithetic=bool(settings["actual_antithetic"]),
    )
    return {
        "bsm_prediction": prediction.price,
        "bsm_prediction_standard_error": prediction.standard_error,
        "actual_mc_price": actual.price,
        "actual_mc_standard_error": actual.standard_error,
        "actual_mc_ci95_low": actual.confidence_interval_95[0],
        "actual_mc_ci95_high": actual.confidence_interval_95[1],
        "pricing_error": prediction.price - actual.price,
        "absolute_error": abs(prediction.price - actual.price),
    }


def run_evaluation(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    columns = config["columns"]
    contract = config["contract"]
    settings = config["monte_carlo_evaluation"]
    frame = pd.read_csv(PROJECT_ROOT / config["input_path"])
    selected = select_evaluation_rows(frame, settings, columns["date"])
    rate_divisor = float(config["parameter_transforms"]["risk_free_rate_divisor"])
    rows: list[dict[str, Any]] = []
    for index, feature in selected.iterrows():
        parameters = ChooserParameters(
            spot=float(feature[columns["spot"]]),
            strike=float(contract["strike"]),
            risk_free_rate=float(feature[columns["risk_free_rate"]]) / rate_divisor,
            dividend_yield=float(feature[columns["dividend_yield"]]),
            volatility=float(feature[columns["volatility"]]),
            choice_time=float(contract["choice_time"]),
            maturity=float(contract["maturity"]),
        )
        result = evaluate_parameter_set(parameters, settings, seed_offset=index)
        result.update(
            {
                "date": pd.Timestamp(feature[columns["date"]]).date().isoformat(),
                "spot": parameters.spot,
                "risk_free_rate": parameters.risk_free_rate,
                "dividend_yield": parameters.dividend_yield,
                "volatility": parameters.volatility,
                "vix_close": float(feature[columns["vix"]]),
                "sentiment_available": int(feature[columns["sentiment_available"]]),
            }
        )
        rows.append(result)

    results = pd.DataFrame(rows)
    quantile = float(config["regimes"]["high_volatility_quantile"])
    vix_threshold = float(pd.to_numeric(frame[columns["vix"]], errors="coerce").quantile(quantile))
    results["volatility_regime"] = np.where(
        results["vix_close"] >= vix_threshold, "high", "normal"
    )
    results["sentiment_coverage"] = np.where(
        results["sentiment_available"] == 1, "available", "unavailable"
    )
    metrics = error_metrics(
        results["actual_mc_price"].to_numpy(), results["bsm_prediction"].to_numpy()
    )
    metrics_by_volatility = {
        str(name): error_metrics(
            group["actual_mc_price"].to_numpy(), group["bsm_prediction"].to_numpy()
        )
        for name, group in results.groupby("volatility_regime")
    }
    metrics_by_sentiment = {
        str(name): error_metrics(
            group["actual_mc_price"].to_numpy(), group["bsm_prediction"].to_numpy()
        )
        for name, group in results.groupby("sentiment_coverage")
    }

    paper_parameters, _ = load_week3_config()
    paper_anchor = evaluate_parameter_set(paper_parameters, settings, seed_offset=0)
    report = {
        "evaluation_status": "complete",
        "actual_price_definition": settings["actual_price_definition"],
        "important_interpretation": (
            "These metrics measure paper-rule/Monte-Carlo numerical baseline error, "
            "not error against an independently observed market transaction."
        ),
        "observations": len(results),
        "date_range": [results["date"].min(), results["date"].max()],
        "prediction_paths_per_observation": int(settings["prediction_paths"]),
        "actual_paths_per_observation": int(settings["actual_paths"]),
        "vix_high_threshold": vix_threshold,
        "metrics": metrics,
        "metrics_by_volatility_regime": metrics_by_volatility,
        "metrics_by_sentiment_coverage": metrics_by_sentiment,
        "mean_actual_mc_standard_error": float(results["actual_mc_standard_error"].mean()),
        "week3_paper_parameter_anchor": paper_anchor,
    }
    return results, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Week 4 Monte Carlo evaluation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--rows-output", type=Path, default=DEFAULT_ROWS_PATH)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows, report = run_evaluation(config)
    args.rows_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.rows_output, index=False)
    args.report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
