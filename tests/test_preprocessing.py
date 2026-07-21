from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.preprocess_data import (
    DataQualityError,
    _read_csv,
    add_features,
    align_and_clean,
    load_config,
)


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()

    def make_datasets(self, periods: int = 90) -> dict[str, pd.DataFrame]:
        dates = pd.bdate_range("2018-01-02", periods=periods)
        index = np.arange(periods, dtype=float)
        raw_close = 100.0 + index * 0.1
        adjusted_close = 80.0 + index * 0.2

        prices = pd.DataFrame(
            {
                "date": dates,
                "open": raw_close - 0.2,
                "high": raw_close + 0.5,
                "low": raw_close - 0.5,
                "close": raw_close,
                "volume": 1_000_000 + index * 1_000,
                "turnover": 100_000_000 + index * 10_000,
            }
        )
        adjusted = pd.DataFrame(
            {
                "date": dates,
                "open": adjusted_close - 0.2,
                "high": adjusted_close + 0.5,
                "low": adjusted_close - 0.5,
                "close": adjusted_close,
            }
        )
        treasury = pd.DataFrame(
            {
                "date": dates,
                "treasury_3m": 1.5 + index * 0.001,
                "treasury_1y": 1.8 + index * 0.001,
                "treasury_10y": 2.5 + index * 0.001,
            }
        )
        vix = pd.DataFrame(
            {
                "date": dates,
                "vix_close": 15 + np.sin(index / 3) + index * 0.01,
            }
        )
        dividends = pd.DataFrame(
            {"date": [dates[10], dates[70]], "dividend": [0.5, 0.6]}
        )
        return {
            "prices": prices,
            "adjusted_prices": adjusted,
            "treasury": treasury,
            "vix": vix,
            "dividends": dividends,
        }

    def test_returns_use_adjusted_close(self) -> None:
        cleaned = align_and_clean(self.make_datasets(), self.config)
        featured, _ = add_features(cleaned, self.config)
        expected = featured.loc[1, "adjusted_close"] / featured.loc[0, "adjusted_close"] - 1
        self.assertAlmostEqual(featured.loc[1, "daily_return"], expected)
        self.assertNotAlmostEqual(
            featured.loc[1, "daily_return"],
            featured.loc[1, "raw_close"] / featured.loc[0, "raw_close"] - 1,
        )

    def test_alignment_never_backfills_future_macro_data(self) -> None:
        datasets = self.make_datasets()
        first_date = datasets["treasury"].loc[0, "date"]
        datasets["treasury"].loc[0, "treasury_10y"] = np.nan
        cleaned = align_and_clean(datasets, self.config)
        first_value = cleaned.loc[cleaned["date"] == first_date, "treasury_10y"].iloc[0]
        self.assertTrue(pd.isna(first_value))

    def test_missing_adjusted_trading_day_is_rejected(self) -> None:
        datasets = self.make_datasets()
        datasets["adjusted_prices"] = datasets["adjusted_prices"].iloc[1:].copy()
        with self.assertRaisesRegex(DataQualityError, "do not cover every"):
            align_and_clean(datasets, self.config)

    def test_duplicate_dates_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            rows = pd.DataFrame(
                {
                    "date": ["2024-01-02", "2024-01-02"],
                    "open": [1, 1],
                    "high": [1, 1],
                    "low": [1, 1],
                    "close": [1, 1],
                    "volume": [1, 1],
                }
            )
            rows.to_csv(path, index=False)
            with self.assertRaisesRegex(DataQualityError, "duplicate dates"):
                _read_csv(path, "prices")


if __name__ == "__main__":
    unittest.main()
