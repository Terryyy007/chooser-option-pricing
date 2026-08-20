from __future__ import annotations

import json
import unittest

import joblib
import numpy as np
import pandas as pd

from scripts.ml_common import PROJECT_ROOT, regression_metrics


class Week6OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(
            (PROJECT_ROOT / "config" / "week6_tuning.json").read_text(encoding="utf-8")
        )
        cls.predictions = pd.read_csv(
            PROJECT_ROOT / cls.config["outputs"]["test_predictions"]
        )
        cls.metrics = json.loads(
            (PROJECT_ROOT / cls.config["outputs"]["comparative_metrics"]).read_text(
                encoding="utf-8"
            )
        )

    def test_time_series_cv_has_target_horizon_gap(self) -> None:
        self.assertEqual(self.config["time_series_cv"]["gap"], 20)
        self.assertEqual(self.config["time_series_cv"]["n_splits"], 5)

    def test_sealed_test_output_has_expected_rows_and_no_missing_values(self) -> None:
        self.assertEqual(len(self.predictions), 253)
        self.assertFalse(self.predictions.isna().any().any())
        self.assertEqual(self.predictions["date"].min(), "2023-11-30")
        self.assertEqual(self.predictions["date"].max(), "2024-12-02")

    def test_reported_route1_metrics_match_saved_predictions(self) -> None:
        calculated = regression_metrics(
            self.predictions["actual_mc_price"],
            self.predictions["route1_rf_bsm_price"],
        )
        reported = self.metrics["price_metrics"]["route1_random_forest_plus_bsm"]
        for name in ["mae", "rmse", "r2"]:
            self.assertAlmostEqual(calculated[name], reported[name], places=12)

    def test_route2_inputs_do_not_contain_supervised_targets(self) -> None:
        model_path = (
            PROJECT_ROOT
            / self.config["outputs"]["models_directory"]
            / "route2_gradient_boosting_final.pkl"
        )
        pipeline = joblib.load(model_path)
        inputs = set(pipeline.feature_names_in_)
        self.assertNotIn("future_realized_vol_20d", inputs)
        self.assertNotIn("actual_mc_price", inputs)
        self.assertNotIn("actual_mc_standard_error", inputs)

    def test_final_predictions_are_nonnegative(self) -> None:
        self.assertTrue((self.predictions["route1_rf_bsm_price"] >= 0).all())
        self.assertTrue((self.predictions["route2_gbr_price"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
