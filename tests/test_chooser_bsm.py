from __future__ import annotations

import unittest

import numpy as np

from scripts.chooser_bsm import (
    ChooserParameters,
    risk_neutral_drift,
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
