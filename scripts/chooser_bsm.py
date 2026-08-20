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


def _normal_cdf(value: float) -> float:
    """Standard normal cumulative distribution function without SciPy."""
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def european_bsm_price(
    parameters: ChooserParameters,
    option_type: str,
    maturity: float | None = None,
    strike: float | None = None,
) -> float:
    """Price a dividend-paying European call or put under BSM.

    ``maturity`` and ``strike`` overrides are used by the chooser closed form.
    All rates and volatilities are decimal values, not percentages.
    """
    parameters.validate()
    tau = parameters.maturity if maturity is None else float(maturity)
    exercise = parameters.strike if strike is None else float(strike)
    if tau <= 0:
        raise ValueError("maturity must be positive")
    if exercise <= 0:
        raise ValueError("strike must be positive")

    sigma_sqrt_tau = parameters.volatility * math.sqrt(tau)
    d1 = (
        math.log(parameters.spot / exercise)
        + (
            parameters.risk_free_rate
            - parameters.dividend_yield
            + 0.5 * parameters.volatility**2
        )
        * tau
    ) / sigma_sqrt_tau
    d2 = d1 - sigma_sqrt_tau
    discounted_spot = parameters.spot * math.exp(
        -parameters.dividend_yield * tau
    )
    discounted_strike = exercise * math.exp(
        -parameters.risk_free_rate * tau
    )

    normalized_type = option_type.upper()
    if normalized_type == "CALL":
        return discounted_spot * _normal_cdf(d1) - discounted_strike * _normal_cdf(d2)
    if normalized_type == "PUT":
        return discounted_strike * _normal_cdf(-d2) - discounted_spot * _normal_cdf(-d1)
    raise ValueError("option_type must be CALL or PUT")


def simple_chooser_closed_form(parameters: ChooserParameters) -> float:
    """Return the no-arbitrage value of a simple European chooser option.

    At the choice date the holder compares the remaining-maturity call and put.
    Put-call parity makes the value equal to a final-maturity call plus a scaled
    choice-date put. This is a deterministic benchmark for Monte Carlo results.
    """
    parameters.validate()
    remaining_time = parameters.maturity - parameters.choice_time
    adjusted_strike = parameters.strike * math.exp(
        -(
            parameters.risk_free_rate - parameters.dividend_yield
        )
        * remaining_time
    )
    final_call = european_bsm_price(parameters, "CALL")
    choice_date_put = european_bsm_price(
        parameters,
        "PUT",
        maturity=parameters.choice_time,
        strike=adjusted_strike,
    )
    return final_call + math.exp(
        -parameters.dividend_yield * remaining_time
    ) * choice_date_put


def risk_neutral_drift(parameters: ChooserParameters) -> float:
    """Return alpha in the paper's GBM equation."""
    parameters.validate()
    return parameters.risk_free_rate - parameters.dividend_yield


def optimal_choice_threshold(parameters: ChooserParameters) -> float:
    """Stock-price boundary where the remaining call and put have equal value."""
    parameters.validate()
    remaining_time = parameters.maturity - parameters.choice_time
    return parameters.strike * math.exp(
        -(parameters.risk_free_rate - parameters.dividend_yield) * remaining_time
    )


def generate_antithetic_shocks(
    number_of_paths: int,
    seed: int,
) -> np.ndarray:
    """Return reproducible two-period standard-normal shocks.

    The same shock matrix can be reused across valuation dates (common random
    numbers).  This keeps Monte Carlo labels reproducible and reduces noise in
    cross-date comparisons without changing any single label's distribution.
    """
    if number_of_paths < 2:
        raise ValueError("number_of_paths must be at least 2")
    rng = np.random.default_rng(seed)
    half = (number_of_paths + 1) // 2
    shocks = rng.standard_normal((half, 2))
    return np.vstack((shocks, -shocks))[:number_of_paths]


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


def simulate_optimal_chooser(
    parameters: ChooserParameters,
    number_of_paths: int = 1_000_000,
    seed: int = 20240823,
    antithetic: bool = True,
) -> MonteCarloResult:
    """Estimate the chooser value using the no-arbitrage choice boundary.

    This differs from the paper replication only when the adjusted boundary
    ``K exp(-(r-q)(T2-T1))`` differs from the paper's simplified boundary K.
    """
    if antithetic:
        shocks = generate_antithetic_shocks(number_of_paths, seed)
    else:
        rng = np.random.default_rng(seed)
        shocks = rng.standard_normal((number_of_paths, 2))
    return simulate_optimal_chooser_from_shocks(parameters, shocks, seed=seed)


def simulate_optimal_chooser_from_shocks(
    parameters: ChooserParameters,
    shocks: np.ndarray,
    seed: int = -1,
) -> MonteCarloResult:
    """Price an optimal simple chooser using a supplied shock matrix."""
    parameters.validate()
    shock_array = np.asarray(shocks, dtype=float)
    if shock_array.ndim != 2 or shock_array.shape[1] != 2:
        raise ValueError("shocks must have shape (number_of_paths, 2)")
    number_of_paths = int(shock_array.shape[0])
    if number_of_paths < 2:
        raise ValueError("at least two shock paths are required")

    first_period = parameters.choice_time
    second_period = parameters.maturity - parameters.choice_time
    log_drift = (
        parameters.risk_free_rate
        - parameters.dividend_yield
        - 0.5 * parameters.volatility**2
    )
    choice_stock = parameters.spot * np.exp(
        log_drift * first_period
        + parameters.volatility * math.sqrt(first_period) * shock_array[:, 0]
    )
    final_stock = choice_stock * np.exp(
        log_drift * second_period
        + parameters.volatility * math.sqrt(second_period) * shock_array[:, 1]
    )
    choose_call = choice_stock >= optimal_choice_threshold(parameters)
    call_payoff = np.maximum(final_stock - parameters.strike, 0.0)
    put_payoff = np.maximum(parameters.strike - final_stock, 0.0)
    payoff = np.where(choose_call, call_payoff, put_payoff)
    discounted = math.exp(-parameters.risk_free_rate * parameters.maturity) * payoff
    price = float(discounted.mean())
    standard_error = float(discounted.std(ddof=1) / math.sqrt(number_of_paths))
    radius = 1.96 * standard_error
    return MonteCarloResult(
        price=price,
        standard_error=standard_error,
        confidence_interval_95=(price - radius, price + radius),
        call_choice_fraction=float(np.mean(choose_call)),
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
        "closed_form_simple_chooser": simple_chooser_closed_form(parameters),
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
