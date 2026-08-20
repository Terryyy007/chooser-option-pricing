from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.ml_common import (
    PROJECT_ROOT,
    assign_purged_splits,
    forward_realized_volatility,
    load_json,
    make_route1_model,
    make_route2_model,
    validate_feature_schema,
)


class Week5ModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_json(PROJECT_ROOT / "config" / "week5_ml.json")

    def test_forward_volatility_uses_t_plus_one_through_t_plus_h(self) -> None:
        returns = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05])
        result = forward_realized_volatility(returns, horizon=2, annualization_factor=2)
        self.assertAlmostEqual(result.iloc[0], np.sqrt(0.02**2 + 0.03**2))
        self.assertAlmostEqual(result.iloc[1], np.sqrt(0.03**2 + 0.04**2))
        self.assertTrue(np.isnan(result.iloc[-2]))
        self.assertTrue(np.isnan(result.iloc[-1]))

    def test_purged_split_prevents_target_overlap(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.bdate_range("2020-01-01", periods=200),
                "future_realized_vol_20d": np.linspace(0.1, 0.3, 200),
            }
        )
        result = assign_purged_splits(frame, self.config)
        horizon = self.config["volatility_target_horizon"]
        train_last = result.index[result["split"] == "train"].max()
        validation_first = result.index[result["split"] == "validation"].min()
        validation_last = result.index[result["split"] == "validation"].max()
        test_first = result.index[result["split"] == "test"].min()
        self.assertLessEqual(train_last + horizon, validation_first - 1)
        self.assertLessEqual(validation_last + horizon, test_first - 1)

    def test_week2_feature_list_matches_documented_schema(self) -> None:
        feature_document = (PROJECT_ROOT / "docs" / "feature_dictionary.md").read_text(
            encoding="utf-8"
        )
        self.assertEqual(len(self.config["features"]), 24)
        for feature in self.config["features"]:
            self.assertIn(f"`{feature}`", feature_document)

    def test_diagnostic_columns_are_not_features(self) -> None:
        features = set(self.config["features"])
        self.assertNotIn("return_outlier_flag", features)
        self.assertNotIn("volume_outlier_flag", features)
        self.assertNotIn("jpm_sentiment_signed", features)

    def test_model_types_are_the_approved_single_methods(self) -> None:
        route1 = make_route1_model(self.config["route1"]["parameters"])
        route2 = make_route2_model(self.config["route2"]["parameters"])
        self.assertEqual(type(route1.named_steps["model"]).__name__, "RandomForestRegressor")
        self.assertEqual(type(route2.named_steps["model"]).__name__, "GradientBoostingRegressor")

    def test_route2_does_not_receive_future_target(self) -> None:
        route2_inputs = [self.config["spot_column"], *self.config["features"]]
        self.assertNotIn("future_realized_vol_20d", route2_inputs)
        self.assertNotIn("actual_mc_price", route2_inputs)

    def test_feature_validation_rejects_missing_column(self) -> None:
        frame = pd.DataFrame({"daily_return": [0.01]})
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_feature_schema(frame, self.config["features"])


if __name__ == "__main__":
    unittest.main()
