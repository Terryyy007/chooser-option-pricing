from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_week4_baseline import build_baseline, error_metrics
from scripts.evaluate_week4_market_replication import (
    interpolated_quote,
    normalize_chain,
    replicate_one_date,
)
from scripts.evaluate_week4_monte_carlo import (
    evaluate_parameter_set,
    select_evaluation_rows,
)
from scripts.chooser_bsm import ChooserParameters
from scripts.pull_jpm_options import fetch_historical_chain


CONFIG = {
    "columns": {
        "date": "date",
        "spot": "spot",
        "risk_free_rate": "rate",
        "volatility": "volatility",
        "dividend_yield": "dividend_yield",
        "vix": "vix",
        "sentiment": "sentiment",
        "sentiment_available": "sentiment_available",
        "actual_price": "actual_chooser_price",
    },
    "parameter_transforms": {"risk_free_rate_divisor": 100.0},
    "contract": {"strike": 150.0, "choice_time": 0.5, "maturity": 1.0},
    "regimes": {"high_volatility_quantile": 0.8},
}


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "spot": [145.0, 150.0, 155.0],
            "rate": [4.0, 4.0, 4.0],
            "volatility": [0.20, 0.25, 0.30],
            "dividend_yield": [0.02, 0.02, 0.02],
            "vix": [14.0, 18.0, 30.0],
            "sentiment": [-0.2, 0.0, 0.4],
            "sentiment_available": [1, 1, 0],
        }
    )


class ErrorMetricTests(unittest.TestCase):
    def test_known_error_metrics(self) -> None:
        metrics = error_metrics(np.array([1.0, 2.0]), np.array([2.0, 4.0]))
        self.assertAlmostEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))
        self.assertEqual(metrics["observations"], 2)

    def test_metrics_reject_misaligned_arrays(self) -> None:
        with self.assertRaises(ValueError):
            error_metrics(np.array([1.0]), np.array([1.0, 2.0]))


class BaselineBuildTests(unittest.TestCase):
    def test_missing_observed_prices_never_produce_fake_metrics(self) -> None:
        predictions, report = build_baseline(sample_frame(), CONFIG)
        self.assertEqual(report["evaluation_status"], "blocked_missing_actual_prices")
        self.assertIsNone(report["metrics"])
        self.assertEqual(len(predictions), 3)
        self.assertTrue((predictions["bsm_chooser_price"] > 0).all())

    def test_observed_prices_enable_metrics_and_regime_breakdown(self) -> None:
        frame = sample_frame()
        frame["actual_chooser_price"] = [20.0, 21.0, 22.0]
        _, report = build_baseline(frame, CONFIG)
        self.assertEqual(report["evaluation_status"], "complete")
        self.assertEqual(report["metrics"]["observations"], 3)
        self.assertIn("high", report["metrics_by_volatility_regime"])
        self.assertIn("normal", report["metrics_by_volatility_regime"])


class MarketReplicationTests(unittest.TestCase):
    def test_strike_quote_is_linearly_interpolated(self) -> None:
        chain = pd.DataFrame(
            {
                "expiration": pd.to_datetime(["2022-02-18", "2022-02-18"]),
                "strike": [150.0, 155.0],
                "type": ["put", "put"],
                "bid": [10.0, 14.0],
                "ask": [12.0, 16.0],
            }
        )
        quote = interpolated_quote(
            chain, "put", pd.Timestamp("2022-02-18"), 152.5, 10.0
        )
        self.assertAlmostEqual(quote["bid"], 12.0)
        self.assertAlmostEqual(quote["ask"], 14.0)
        self.assertTrue(quote["interpolated"])

    def test_two_leg_replication_builds_bid_mid_and_ask(self) -> None:
        feature = pd.Series(
            {
                "date": "2021-08-23",
                "spot": 156.7,
                "rate": 0.15,
                "volatility": 0.282,
                "dividend_yield": 0.0233,
                "vix": 17.15,
                "sentiment_available": 1,
            }
        )
        raw_chain = pd.DataFrame(
            {
                "expiration": ["2022-02-18", "2022-02-18", "2022-08-19"],
                "strike": [150.0, 155.0, 150.0],
                "type": ["put", "put", "call"],
                "bid": [10.0, 14.0, 20.0],
                "ask": [12.0, 16.0, 22.0],
            }
        )
        row = replicate_one_date(feature, raw_chain, {
            **CONFIG,
            "historical_options": {
                "max_expiration_gap_days": 10,
                "max_strike_gap": 10.0,
            },
        })
        self.assertLess(row["market_replication_bid"], row["market_replication_mid"])
        self.assertLess(row["market_replication_mid"], row["market_replication_ask"])
        self.assertTrue(row["put_interpolated"])

    def test_chain_normalization_accepts_cboe_aliases(self) -> None:
        chain = normalize_chain(
            pd.DataFrame(
                {
                    "expiry": ["2022-02-18"],
                    "strike": [150.0],
                    "option_type": ["P"],
                    "bid_eod": [10.0],
                    "ask_eod": [11.0],
                }
            ),
            "2021-08-23",
        )
        self.assertEqual(chain.iloc[0]["type"], "put")


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"Information": "This is a premium endpoint."}


class _FakeSession:
    @staticmethod
    def get(*args, **kwargs) -> _FakeResponse:
        return _FakeResponse()


class OptionsPullTests(unittest.TestCase):
    def test_premium_denial_has_explicit_error(self) -> None:
        with self.assertRaises(PermissionError):
            fetch_historical_chain(
                "2021-08-23", "secret-key", session=_FakeSession
            )


class MonteCarloEvaluationTests(unittest.TestCase):
    def test_anchor_date_is_forced_into_periodic_sample(self) -> None:
        frame = pd.DataFrame(
            {"date": pd.date_range("2021-08-20", periods=8, freq="B")}
        )
        selected = select_evaluation_rows(
            frame,
            {
                "start_date": "2021-08-20",
                "end_date": "2021-08-31",
                "sample_every_n_trading_days": 5,
                "include_dates": ["2021-08-23"],
            },
            "date",
        )
        self.assertIn(pd.Timestamp("2021-08-23"), selected["date"].tolist())

    def test_mc_reference_evaluation_has_expected_fields(self) -> None:
        result = evaluate_parameter_set(
            ChooserParameters(156.7, 150.0, 0.0015, 0.0233, 0.282, 0.5, 1.0),
            {
                "prediction_paths": 10_000,
                "actual_paths": 20_000,
                "prediction_seed": 1,
                "actual_seed": 2,
                "prediction_antithetic": False,
                "actual_antithetic": True,
            },
        )
        self.assertIn("actual_mc_price", result)
        self.assertGreater(result["actual_mc_standard_error"], 0)


if __name__ == "__main__":
    unittest.main()
