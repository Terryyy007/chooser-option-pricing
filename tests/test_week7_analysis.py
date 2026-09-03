"""Unit tests for Week 7 scenario construction and Route 1 pricing."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_week7 import (
    build_baseline,
    build_walk_forward_windows,
    identify_worst_case_dates,
    sensitivity_analysis,
    summarize_worst_case,
)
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

    def test_baseline_uses_development_medians(self):
        frame = pd.DataFrame({"a": [1.0, 100.0, 3.0], "b": [2.0, 4.0, 6.0]})
        baseline = build_baseline(frame, ["a", "b"])
        self.assertEqual(baseline.iloc[0].to_dict(), {"a": 3.0, "b": 4.0})

    def test_worst_case_rules_boundaries_event_merging_and_overlap(self):
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=8, freq="B"),
                "vix_change_5d": [0.1, 0.5, 0.2, 0.2, 0.6, 0.1, 0.2, 0.5],
                "vix_close": np.arange(8) + 20.0,
                "treasury_1y": [1.0, 1.0, 1.1, 3.0, 3.1, 3.2, 1.0, 3.0],
            }
        )
        rules = {
            "volatility_spike_5d_threshold": 0.5,
            "rate_lookback_trading_days": 3,
            "rate_spike_percentage_points": 2.0,
            "volatility_event_merge_gap_trading_days": 3,
        }
        events = identify_worst_case_dates(frame, rules)
        self.assertIn(frame.loc[1, "date"], set(events["date"]))
        self.assertEqual(events.loc[events["date"] == frame.loc[1, "date"], "volatility_event_id"].iloc[0], "V001")
        self.assertEqual(events.loc[events["date"] == frame.loc[4, "date"], "volatility_event_id"].iloc[0], "V001")
        overlap = events.loc[events["date"] == frame.loc[7, "date"]].iloc[0]
        self.assertTrue(overlap["is_volatility_spike"])
        self.assertTrue(overlap["is_rate_spike"])
        self.assertEqual(overlap["event_type"], "volatility_and_rate_spike")

    def test_walk_forward_window_enforces_purge_and_minimum_history(self):
        frame = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=400, freq="B")})
        events = pd.DataFrame(
            {
                "date": [frame.loc[200, "date"], frame.loc[300, "date"]],
                "row_position": [200, 300],
            }
        )
        windows = build_walk_forward_windows(frame, events, purge_gap=20, minimum_training_observations=252)
        first, second = windows.iloc[0], windows.iloc[1]
        self.assertEqual(first["training_observations"], 180)
        self.assertFalse(first["eligible"])
        self.assertEqual(second["training_observations"], 280)
        self.assertTrue(second["eligible"])
        self.assertEqual(second["training_cutoff_date"], frame.loc[279, "date"])

    def test_worst_case_summary_counts_overlap_once_overall(self):
        analysis = pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-03-01", "2022-06-01"]),
                "evaluation_status": ["evaluated", "evaluated"],
                "is_volatility_spike": [True, True],
                "is_rate_spike": [False, True],
                "volatility_event_id": ["V001", "V002"],
                "rate_event_id": [pd.NA, "R001"],
                "actual_future_volatility": [0.4, 0.3],
                "route1_predicted_volatility": [0.35, 0.28],
                "current_realized_volatility": [0.2, 0.4],
                "actual_mc_price": [20.0, 30.0],
                "route1_rf_bsm_price": [19.0, 29.0],
                "baseline_current_vol_bsm_price": [17.0, 34.0],
            }
        )
        summary = summarize_worst_case(analysis).set_index("group")
        self.assertEqual(summary.loc["all_worst_case_dates", "observations"], 2)
        self.assertEqual(summary.loc["rate_spike", "observations"], 1)
        self.assertGreater(summary.loc["all_worst_case_dates", "route1_price_mae_improvement_pct"], 0.0)

    def test_real_dataset_finds_covid_rate_hike_and_august_2024(self):
        frame = pd.read_csv(ROOT / "data" / "modeling" / "week5_model_dataset.csv", parse_dates=["date"])
        rules = {
            "volatility_spike_5d_threshold": 0.5,
            "rate_lookback_trading_days": 126,
            "rate_spike_percentage_points": 2.0,
            "volatility_event_merge_gap_trading_days": 10,
        }
        events = identify_worst_case_dates(frame, rules)
        volatility_dates = set(events.loc[events["is_volatility_spike"], "date"].dt.strftime("%Y-%m-%d"))
        rate_dates = set(events.loc[events["is_rate_spike"], "date"].dt.strftime("%Y-%m-%d"))
        self.assertIn("2020-03-12", volatility_dates)
        self.assertIn("2024-08-05", volatility_dates)
        self.assertIn("2022-06-08", rate_dates)


if __name__ == "__main__":
    unittest.main()
