from __future__ import annotations

import unittest

import numpy as np

from scripts.chooser_bsm import (
    ChooserParameters,
    european_bsm_price,
    generate_antithetic_shocks,
    optimal_choice_threshold,
    risk_neutral_drift,
    simple_chooser_closed_form,
    simulate_optimal_chooser,
    simulate_optimal_chooser_from_shocks,
    simulate_paper_chooser,
    simulate_paper_paths,
)


PAPER_PARAMETERS = ChooserParameters(
    spot=156.7,
    strike=150.0,
    risk_free_rate=0.0015,
    dividend_yield=0.0233,
    volatility=0.282,
    choice_time=0.5,
    maturity=1.0,
)


class ChooserBsmTests(unittest.TestCase):
    def test_optimal_boundary_uses_rates_and_dividends(self) -> None:
        expected = PAPER_PARAMETERS.strike * np.exp(
            -(PAPER_PARAMETERS.risk_free_rate - PAPER_PARAMETERS.dividend_yield)
            * (PAPER_PARAMETERS.maturity - PAPER_PARAMETERS.choice_time)
        )
        self.assertAlmostEqual(optimal_choice_threshold(PAPER_PARAMETERS), expected)

    def test_optimal_monte_carlo_agrees_with_closed_form(self) -> None:
        result = simulate_optimal_chooser(
            PAPER_PARAMETERS, number_of_paths=200_000, seed=42, antithetic=True
        )
        exact = simple_chooser_closed_form(PAPER_PARAMETERS)
        self.assertLess(abs(result.price - exact), 3 * result.standard_error)

    def test_supplied_common_shocks_are_reproducible(self) -> None:
        shocks = generate_antithetic_shocks(20_000, seed=91)
        first = simulate_optimal_chooser_from_shocks(PAPER_PARAMETERS, shocks, seed=91)
        second = simulate_optimal_chooser_from_shocks(PAPER_PARAMETERS, shocks, seed=91)
        self.assertEqual(first, second)
        np.testing.assert_allclose(shocks[:10_000], -shocks[10_000:])

    def test_european_prices_satisfy_put_call_parity(self) -> None:
        call = european_bsm_price(PAPER_PARAMETERS, "CALL")
        put = european_bsm_price(PAPER_PARAMETERS, "PUT")
        expected = (
            PAPER_PARAMETERS.spot
            * np.exp(-PAPER_PARAMETERS.dividend_yield * PAPER_PARAMETERS.maturity)
            - PAPER_PARAMETERS.strike
            * np.exp(-PAPER_PARAMETERS.risk_free_rate * PAPER_PARAMETERS.maturity)
        )
        self.assertAlmostEqual(call - put, expected, places=10)

    def test_simple_chooser_dominates_component_options(self) -> None:
        chooser = simple_chooser_closed_form(PAPER_PARAMETERS)
        self.assertGreater(chooser, european_bsm_price(PAPER_PARAMETERS, "CALL"))
        self.assertGreater(chooser, european_bsm_price(PAPER_PARAMETERS, "PUT"))

    def test_alpha_is_r_minus_q(self) -> None:
        self.assertAlmostEqual(risk_neutral_drift(PAPER_PARAMETERS), -0.0218)

    def test_choice_is_based_only_on_choice_stock_and_strike(self) -> None:
        paths = simulate_paper_paths(
            PAPER_PARAMETERS,
            number_of_paths=1_000,
            seed=7,
            antithetic=True,
        )
        expected = np.where(
            paths["choice_stock"] >= PAPER_PARAMETERS.strike,
            "CALL",
            "PUT",
        )
        np.testing.assert_array_equal(paths["choice"], expected)

    def test_payoff_uses_selected_option(self) -> None:
        paths = simulate_paper_paths(
            PAPER_PARAMETERS,
            number_of_paths=1_000,
            seed=11,
            antithetic=True,
        )
        expected = np.where(
            paths["choice"] == "CALL",
            np.maximum(paths["final_stock"] - PAPER_PARAMETERS.strike, 0.0),
            np.maximum(PAPER_PARAMETERS.strike - paths["final_stock"], 0.0),
        )
        np.testing.assert_allclose(paths["payoff"], expected)

    def test_seed_makes_result_reproducible(self) -> None:
        first = simulate_paper_chooser(
            PAPER_PARAMETERS, number_of_paths=10_000, seed=123
        )
        second = simulate_paper_chooser(
            PAPER_PARAMETERS, number_of_paths=10_000, seed=123
        )
        self.assertEqual(first, second)

    def test_paper_table_payoffs_are_arithmetically_consistent(self) -> None:
        first_stock = [
            118.33, 222.63, 186.53, 164.08, 159.09,
            186.73, 106.61, 163.06, 129.26, 115.41,
        ]
        final_stock = [
            116.77, 192.89, 192.94, 148.77, 116.78,
            128.12, 90.52, 179.61, 144.82, 136.50,
        ]
        reported = [
            33.23, 42.89, 42.94, 0.0, 0.0,
            0.0, 59.48, 29.61, 5.18, 13.50,
        ]
        for first, final, payoff in zip(first_stock, final_stock, reported):
            calculated = (
                max(final - 150.0, 0.0)
                if first >= 150.0
                else max(150.0 - final, 0.0)
            )
            self.assertAlmostEqual(calculated, payoff, places=2)


if __name__ == "__main__":
    unittest.main()
