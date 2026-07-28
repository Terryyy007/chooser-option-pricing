from __future__ import annotations

import math
import unittest

from scripts.chooser_bsm import (
    ChooserParameters,
    bsm_price,
    chooser_decision_threshold,
    simple_chooser_closed_form,
    simulate_chooser,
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
    def test_put_call_parity_with_dividends(self) -> None:
        p = PAPER_PARAMETERS
        call = bsm_price(
            p.spot, p.strike, p.risk_free_rate, p.dividend_yield,
            p.volatility, p.maturity, "call"
        )
        put = bsm_price(
            p.spot, p.strike, p.risk_free_rate, p.dividend_yield,
            p.volatility, p.maturity, "put"
        )
        parity = (
            p.spot * math.exp(-p.dividend_yield * p.maturity)
            - p.strike * math.exp(-p.risk_free_rate * p.maturity)
        )
        self.assertAlmostEqual(call - put, parity, places=10)

    def test_chooser_is_more_valuable_than_either_plain_option(self) -> None:
        p = PAPER_PARAMETERS
        chooser = simple_chooser_closed_form(p)
        call = bsm_price(
            p.spot, p.strike, p.risk_free_rate, p.dividend_yield,
            p.volatility, p.maturity, "call"
        )
        put = bsm_price(
            p.spot, p.strike, p.risk_free_rate, p.dividend_yield,
            p.volatility, p.maturity, "put"
        )
        self.assertGreater(chooser, max(call, put))

    def test_optimal_threshold_equalizes_choice_date_values(self) -> None:
        p = PAPER_PARAMETERS
        threshold = chooser_decision_threshold(p)
        remaining = p.maturity - p.choice_time
        call = bsm_price(
            threshold, p.strike, p.risk_free_rate, p.dividend_yield,
            p.volatility, remaining, "call"
        )
        put = bsm_price(
            threshold, p.strike, p.risk_free_rate, p.dividend_yield,
            p.volatility, remaining, "put"
        )
        self.assertAlmostEqual(call, put, places=10)
        self.assertNotAlmostEqual(threshold, p.strike, places=2)

    def test_monte_carlo_matches_closed_form(self) -> None:
        p = PAPER_PARAMETERS
        closed_form = simple_chooser_closed_form(p)
        result = simulate_chooser(
            p,
            number_of_paths=250_000,
            seed=20210723,
            choice_rule="optimal",
            antithetic=True,
        )
        self.assertLessEqual(
            abs(result.price - closed_form),
            3.0 * result.standard_error,
        )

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
