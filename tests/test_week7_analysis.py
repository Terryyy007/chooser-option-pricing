"""Unit tests for Week 7 scenario construction and Route 1 pricing."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_week7 import build_baseline, joint_stress_test, sensitivity_analysis
from chooser_bsm import ChooserParameters


class DummyLogVolModel:
    def predict(self, frame):
        return np.log(0.20 + 0.01 * frame["x"].to_numpy())


class Week7AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.contract = ChooserParameters(156.7, 150.0, 0.0015, 0.0233, 0.282, 0.5, 1.0)

    def test_sensitivity_changes_one_feature_at_a_time(self):
        frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0, 40.0]})
        detail, summary = sensitivity_analysis(DummyLogVolModel(), frame, ["x", "y"], self.contract, [0.1, 0.5, 0.9])
        self.assertEqual(set(detail["feature"]), {"x", "y"})
        self.assertGreater(summary.set_index("feature").loc["x", "price_range"], 0.0)
        self.assertAlmostEqual(summary.set_index("feature").loc["y", "price_range"], 0.0)

    def test_joint_stress_applies_volatility_and_rate_together(self):
        baseline = pd.DataFrame({"x": [1.0], "rv": [0.2], "rate": [1.0]})
        result = joint_stress_test(DummyLogVolModel(), baseline, self.contract, {"volatility_multiplier": 1.5, "volatility_features": ["rv"], "rate_hike_basis_points": 200, "rate_level_features": ["rate"]})
        stressed = result.iloc[1]
        self.assertEqual(stressed["rate_hike_basis_points"], 200)
        self.assertAlmostEqual(stressed["pricing_rate"], 0.0215)
        self.assertTrue(np.isfinite(stressed["option_price"]))

    def test_baseline_uses_development_medians(self):
        frame = pd.DataFrame({"a": [1.0, 100.0, 3.0], "b": [2.0, 4.0, 6.0]})
        baseline = build_baseline(frame, ["a", "b"])
        self.assertEqual(baseline.iloc[0].to_dict(), {"a": 3.0, "b": 4.0})


if __name__ == "__main__":
    unittest.main()
