"""Black-Scholes-Merton pricing tools for a simple European chooser option.

The module supports two simulation rules:

* ``optimal`` compares the remaining Black-Scholes call and put values at the
  choice date. This is the economically correct simple-chooser rule.
* ``paper_replication`` follows Huang, Wang, and Wan (2021) and chooses a call
  when the choice-date stock price is at least the strike.

All rates, dividend yields, volatilities, and times are annualized decimals.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week3_bsm_chooser.json"
OptionType = Literal["call", "put"]
ChoiceRule = Literal["optimal", "paper_replication"]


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
    choice_rule: str


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def bsm_price(
    spot: float,
    strike: float,
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    time_to_maturity: float,
    option_type: OptionType,
) -> float:
    """Return a dividend-adjusted European BSM call or put price."""
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if volatility <= 0:
        raise ValueError("volatility must be positive")
    if time_to_maturity < 0:
        raise ValueError("time_to_maturity cannot be negative")
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    if time_to_maturity == 0:
        payoff = spot - strike if option_type == "call" else strike - spot
        return max(payoff, 0.0)

    root_time = math.sqrt(time_to_maturity)
    d1 = (
        math.log(spot / strike)
        + (
            risk_free_rate
            - dividend_yield
            + 0.5 * volatility * volatility
        )
        * time_to_maturity
    ) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    discounted_spot = spot * math.exp(-dividend_yield * time_to_maturity)
    discounted_strike = strike * math.exp(
        -risk_free_rate * time_to_maturity
    )

    if option_type == "call":
        return (
            discounted_spot * _normal_cdf(d1)
            - discounted_strike * _normal_cdf(d2)
        )
    return (
        discounted_strike * _normal_cdf(-d2)
        - discounted_spot * _normal_cdf(-d1)
    )


def chooser_decision_threshold(parameters: ChooserParameters) -> float:
    """Stock level at the choice date where remaining call and put are equal."""
    parameters.validate()
    remaining = parameters.maturity - parameters.choice_time
    return parameters.strike * math.exp(
        -(parameters.risk_free_rate - parameters.dividend_yield) * remaining
    )


def simple_chooser_closed_form(parameters: ChooserParameters) -> float:
    """Return the closed-form value of an equal-strike, equal-expiry chooser.

    At the choice date the holder selects the more valuable of a European call
    and put, both with the same strike and final maturity.
    """
    parameters.validate()
    call = bsm_price(
        parameters.spot,
        parameters.strike,
        parameters.risk_free_rate,
        parameters.dividend_yield,
        parameters.volatility,
        parameters.maturity,
        "call",
    )
    remaining = parameters.maturity - parameters.choice_time
    transformed_strike = parameters.strike * math.exp(
        -(parameters.risk_free_rate - parameters.dividend_yield) * remaining
    )
    early_put = bsm_price(
        parameters.spot,
        transformed_strike,
        parameters.risk_free_rate,
        parameters.dividend_yield,
        parameters.volatility,
        parameters.choice_time,
        "put",
    )
    return call + math.exp(-parameters.dividend_yield * remaining) * early_put


def simulate_chooser(
    parameters: ChooserParameters,
    number_of_paths: int = 200_000,
    seed: int = 20210723,
    choice_rule: ChoiceRule = "optimal",
    antithetic: bool = True,
) -> MonteCarloResult:
    """Price the chooser with two exact GBM steps under the risk-neutral measure."""
    parameters.validate()
    if number_of_paths < 2:
        raise ValueError("number_of_paths must be at least 2")
    if choice_rule not in {"optimal", "paper_replication"}:
        raise ValueError("unsupported choice_rule")

    rng = np.random.default_rng(seed)
    if antithetic:
        half = (number_of_paths + 1) // 2
        shocks = rng.standard_normal((half, 2))
        shocks = np.vstack((shocks, -shocks))[:number_of_paths]
    else:
        shocks = rng.standard_normal((number_of_paths, 2))

    first_period = parameters.choice_time
    second_period = parameters.maturity - parameters.choice_time
    drift = (
        parameters.risk_free_rate
        - parameters.dividend_yield
        - 0.5 * parameters.volatility**2
    )
    first_stock = parameters.spot * np.exp(
        drift * first_period
        + parameters.volatility * math.sqrt(first_period) * shocks[:, 0]
    )
    final_stock = first_stock * np.exp(
        drift * second_period
        + parameters.volatility * math.sqrt(second_period) * shocks[:, 1]
    )

    if choice_rule == "paper_replication":
        choose_call = first_stock >= parameters.strike
    else:
        choose_call = first_stock >= chooser_decision_threshold(parameters)

    call_payoff = np.maximum(final_stock - parameters.strike, 0.0)
    put_payoff = np.maximum(parameters.strike - final_stock, 0.0)
    payoff = np.where(choose_call, call_payoff, put_payoff)
    discounted_payoff = math.exp(
        -parameters.risk_free_rate * parameters.maturity
    ) * payoff
    price = float(discounted_payoff.mean())
    standard_error = float(
        discounted_payoff.std(ddof=1) / math.sqrt(number_of_paths)
    )
    radius = 1.96 * standard_error
    return MonteCarloResult(
        price=price,
        standard_error=standard_error,
        confidence_interval_95=(price - radius, price + radius),
        call_choice_fraction=float(choose_call.mean()),
        number_of_paths=number_of_paths,
        seed=seed,
        choice_rule=choice_rule,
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
    closed_form = simple_chooser_closed_form(parameters)
    call = bsm_price(
        parameters.spot,
        parameters.strike,
        parameters.risk_free_rate,
        parameters.dividend_yield,
        parameters.volatility,
        parameters.maturity,
        "call",
    )
    put = bsm_price(
        parameters.spot,
        parameters.strike,
        parameters.risk_free_rate,
        parameters.dividend_yield,
        parameters.volatility,
        parameters.maturity,
        "put",
    )
    common = {
        "number_of_paths": int(simulation_config["number_of_paths"]),
        "seed": int(simulation_config["seed"]),
        "antithetic": bool(simulation_config.get("antithetic", True)),
    }
    optimal = simulate_chooser(
        parameters, choice_rule="optimal", **common
    )
    paper = simulate_chooser(
        parameters, choice_rule="paper_replication", **common
    )
    return {
        "parameters": asdict(parameters),
        "bsm_european_call": call,
        "bsm_european_put": put,
        "chooser_closed_form": closed_form,
        "optimal_decision_threshold": chooser_decision_threshold(parameters),
        "optimal_monte_carlo": asdict(optimal),
        "paper_replication_monte_carlo": asdict(paper),
        "optimal_mc_absolute_error": abs(optimal.price - closed_form),
        "closed_form_inside_optimal_mc_95_ci": (
            optimal.confidence_interval_95[0]
            <= closed_form
            <= optimal.confidence_interval_95[1]
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Week 3 BSM chooser-option validation"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parameters, config = load_week3_config(args.config)
    summary = build_validation_summary(parameters, config["simulation"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
