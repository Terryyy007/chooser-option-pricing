"""Paper-style two-period BSM simulation for a European chooser option."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week3_bsm_chooser.json"
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "week 3 results" / "chooser_bsm_results.json"
)


@dataclass(frozen=True)
class ChooserParameters:
    spot: float
    strike: float
    risk_free_rate: float
    dividend_yield: float
    volatility: float
    choice_time: float
    maturity: float

    def validate(self) -> None:
        if self.spot <= 0:
            raise ValueError("spot must be positive")
        if self.strike <= 0:
            raise ValueError("strike must be positive")
        if self.volatility <= 0:
            raise ValueError("volatility must be positive")
        if self.choice_time <= 0:
            raise ValueError("choice_time must be positive")
        if self.maturity <= self.choice_time:
            raise ValueError("maturity must be greater than choice_time")


@dataclass(frozen=True)
class MonteCarloResult:
    price: float
    standard_error: float
    confidence_interval_95: tuple[float, float]
    call_choice_fraction: float
    number_of_paths: int
    seed: int


def risk_neutral_drift(parameters: ChooserParameters) -> float:
    """Return alpha in the paper's GBM equation."""
    parameters.validate()
    return parameters.risk_free_rate - parameters.dividend_yield


def simulate_paper_paths(
    parameters: ChooserParameters,
    number_of_paths: int,
    seed: int,
    antithetic: bool = True,
) -> dict[str, np.ndarray]:
    """Simulate the paper's two periods and choose by comparing S(T1) with K."""
    parameters.validate()
    if number_of_paths < 2:
        raise ValueError("number_of_paths must be at least 2")

    rng = np.random.default_rng(seed)
    if antithetic:
        half = (number_of_paths + 1) // 2
        shocks = rng.standard_normal((half, 2))
        shocks = np.vstack((shocks, -shocks))[:number_of_paths]
    else:
        shocks = rng.standard_normal((number_of_paths, 2))

    first_period = parameters.choice_time
    second_period = parameters.maturity - parameters.choice_time
    alpha = risk_neutral_drift(parameters)
    log_drift = alpha - 0.5 * parameters.volatility**2

    choice_stock = parameters.spot * np.exp(
        log_drift * first_period
        + parameters.volatility * math.sqrt(first_period) * shocks[:, 0]
    )
    final_stock = choice_stock * np.exp(
        log_drift * second_period
        + parameters.volatility * math.sqrt(second_period) * shocks[:, 1]
    )

    choose_call = choice_stock >= parameters.strike
    call_payoff = np.maximum(final_stock - parameters.strike, 0.0)
    put_payoff = np.maximum(parameters.strike - final_stock, 0.0)
    payoff = np.where(choose_call, call_payoff, put_payoff)
    discounted_payoff = (
        math.exp(-parameters.risk_free_rate * parameters.maturity) * payoff
    )

    return {
        "choice_stock": choice_stock,
        "choice": np.where(choose_call, "CALL", "PUT"),
        "final_stock": final_stock,
        "payoff": payoff,
        "discounted_payoff": discounted_payoff,
    }


def simulate_paper_chooser(
    parameters: ChooserParameters,
    number_of_paths: int = 500_000,
    seed: int = 20210823,
    antithetic: bool = True,
) -> MonteCarloResult:
    """Estimate the paper-style chooser price from discounted simulated payoffs."""
    paths = simulate_paper_paths(
        parameters,
        number_of_paths=number_of_paths,
        seed=seed,
        antithetic=antithetic,
    )
    discounted_payoff = paths["discounted_payoff"]
    price = float(discounted_payoff.mean())
    standard_error = float(
        discounted_payoff.std(ddof=1) / math.sqrt(number_of_paths)
    )
    radius = 1.96 * standard_error
    return MonteCarloResult(
        price=price,
        standard_error=standard_error,
        confidence_interval_95=(price - radius, price + radius),
        call_choice_fraction=float(np.mean(paths["choice"] == "CALL")),
        number_of_paths=number_of_paths,
        seed=seed,
    )


def load_week3_config(
    path: Path = DEFAULT_CONFIG_PATH,
) -> tuple[ChooserParameters, dict]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    parameters = ChooserParameters(**config["parameters"])
    parameters.validate()
    return parameters, config


def build_validation_summary(
    parameters: ChooserParameters,
    simulation_config: dict,
) -> dict:
    result = simulate_paper_chooser(
        parameters,
        number_of_paths=int(simulation_config["number_of_paths"]),
        seed=int(simulation_config["seed"]),
        antithetic=bool(simulation_config.get("antithetic", True)),
    )
    return {
        "parameters": asdict(parameters),
        "alpha": risk_neutral_drift(parameters),
        "paper_method_monte_carlo": asdict(result),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Week 3 paper-style BSM chooser simulation"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parameters, config = load_week3_config(args.config)
    summary = build_validation_summary(parameters, config["simulation"])
    output = json.dumps(summary, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
