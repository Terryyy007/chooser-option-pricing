"""Tests for Week 8 dual pricing, uncertainty, and support diagnostics."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_week8_artifacts import empirical_margin
from chooser_bsm import ChooserParameters, simple_chooser_closed_form
from week7_app_support import empirical_interval, evaluate_model_support, quote_dual


class DummyModel:
    def predict(self, frame):
        return np.log(np.full(len(frame), 0.25))


class Week8OutputTests(unittest.TestCase):
    def setUp(self):
        self.contract = ChooserParameters(156.7, 150.0, 0.0015, 0.0233, 0.282, 0.5, 1.0)
        self.uncertainty = {"baseline_bsm_margin_usd": 5.0, "hybrid_ml_bsm_margin_usd": 3.0}

    def test_dual_quote_matches_closed_form(self):
        row = pd.DataFrame({"x": [1.0], "realized_vol_20d": [0.20]})
        quote = quote_dual(DummyModel(), row, ["x"], self.contract, self.uncertainty)
        expected_baseline = simple_chooser_closed_form(replace(self.contract, volatility=0.20))
        expected_hybrid = simple_chooser_closed_form(replace(self.contract, volatility=0.25))
        self.assertAlmostEqual(quote["baseline_bsm_price"], expected_baseline)
        self.assertAlmostEqual(quote["hybrid_ml_bsm_price"], expected_hybrid)
        self.assertEqual(quote["baseline_interval"], [max(0.0, expected_baseline - 5.0), expected_baseline + 5.0])

    def test_empirical_interval_clips_only_lower_bound(self):
        self.assertEqual(empirical_interval(2.0, 5.0), (0.0, 7.0))

    def test_empirical_margin_uses_conservative_observed_quantile(self):
        values = pd.Series([1.0, 2.0, 3.0, 10.0])
        self.assertEqual(empirical_margin(values, 0.75), 10.0)

    def test_support_diagnostic_reports_override_breach(self):
        row = pd.DataFrame({"raw_close": [150.0], "x": [0.5]})
        support = {
            "scope": "train + validation only",
            "model_training_cutoff": "2023-10-31",
            "features": {
                "raw_close": {"minimum": 80.0, "maximum": 171.78},
                "x": {"minimum": 0.0, "maximum": 1.0},
            },
        }
        result = evaluate_model_support(row, support, overrides={"raw_close": 250.0})
        self.assertEqual(result["status"], "out_of_distribution")
        self.assertEqual(result["breach_count"], 1)
        self.assertEqual(result["breaches"][0]["feature"], "raw_close")

    def test_saved_artifacts_have_required_scopes(self):
        support = json.loads((ROOT / "week 8 results" / "model_support.json").read_text(encoding="utf-8"))
        uncertainty = json.loads(
            (ROOT / "week 8 results" / "uncertainty_calibration.json").read_text(encoding="utf-8")
        )
        self.assertEqual(support["scope"], "train + validation only")
        self.assertEqual(support["date_range"], ["2018-03-29", "2023-10-31"])
        self.assertEqual(uncertainty["calibration_observations"], 253)
        self.assertTrue(uncertainty["not_a_confidence_interval"])


if __name__ == "__main__":
    unittest.main()
