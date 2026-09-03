"""Tests for Week 7 app loading, pricing, and refresh status helpers."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from chooser_bsm import ChooserParameters
from refresh_week7_data import auto_refresh_needed, latest_processed_date, refresh, use_cached_data
from week7_app_support import (
    contract_with_market_inputs,
    load_env_values,
    load_latest_feature_row,
    market_inputs_from_feature_row,
    quote_route1,
    read_refresh_status,
)


class DummyModel:
    def predict(self, frame):
        return np.log(np.full(len(frame), 0.25))


class Week7AppTests(unittest.TestCase):
    def test_route1_quote_uses_model_volatility(self):
        contract = ChooserParameters(156.7, 150.0, 0.0015, 0.0233, 0.282, 0.5, 1.0)
        result = quote_route1(DummyModel(), pd.DataFrame({"x": [1.0]}), ["x"], contract)
        self.assertAlmostEqual(result["predicted_volatility"], 0.25)
        self.assertGreater(result["option_price"], 0.0)

    def test_env_parser_does_not_modify_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("FRED_API_KEY=abc\nALPHA_VANTAGE_API_KEY=xyz\n", encoding="utf-8")
            self.assertEqual(load_env_values(path), {"FRED_API_KEY": "abc", "ALPHA_VANTAGE_API_KEY": "xyz"})

    def test_latest_processed_date(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.csv"
            path.write_text("date\n2025-01-02\n2025-01-03\n", encoding="utf-8")
            self.assertEqual(latest_processed_date(path), "2025-01-03")

    def test_refresh_records_missing_key_failure_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            status = Path(directory) / "status.json"
            config = {
                "week5_config_path": "config/week5_ml.json",
                "outputs": {"refresh_status": str(status)},
            }
            with patch("refresh_week7_data.missing_api_keys", return_value=["FRED_API_KEY"]):
                result = refresh(config, download=True)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(read_refresh_status(status)["status"], "failed")

    def test_refresh_records_download_failure_and_preserves_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "status.json"
            modeling = root / "modeling.csv"
            modeling.write_text("date\n2024-12-02\n", encoding="utf-8")
            config = {"week5_config_path": "unused.json", "outputs": {"refresh_status": str(status)}}
            week5 = {"input_path": str(root / "processed.csv"), "model_dataset_path": str(modeling)}
            failed_step = {"script": "pull_raw_data.py", "return_code": 1, "log_tail": "network failure"}
            with patch("refresh_week7_data.missing_api_keys", return_value=[]), patch(
                "refresh_week7_data.load_json", return_value=week5
            ), patch("refresh_week7_data.run_step", return_value=failed_step):
                result = refresh(config, target_market_date="2026-09-01")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["active_source"], "modeling")
            self.assertEqual(result["target_market_date"], "2026-09-01")
            self.assertEqual(result["steps"], [failed_step])

    def test_refresh_success_records_actual_valuation_date(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "status.json"
            processed = root / "processed.csv"
            processed.write_text("date\n2026-08-31\n", encoding="utf-8")
            config = {"week5_config_path": "unused.json", "outputs": {"refresh_status": str(status)}}
            week5 = {"input_path": str(processed), "model_dataset_path": str(root / "modeling.csv")}
            calls = []

            def successful_step(script, target):
                calls.append((script, target))
                return {"script": script, "return_code": 0, "log_tail": "ok"}

            with patch("refresh_week7_data.missing_api_keys", return_value=[]), patch(
                "refresh_week7_data.load_json", return_value=week5
            ), patch("refresh_week7_data.run_step", side_effect=successful_step):
                result = refresh(config, target_market_date="2026-09-01")
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["latest_processed_date"], "2026-08-31")
            self.assertEqual(result["active_source"], "processed")
            self.assertEqual(calls, [("pull_raw_data.py", "2026-09-01"), ("preprocess_data.py", "2026-09-01")])

    def test_cached_mode_uses_saved_dataset_without_network(self):
        config = {
            "week5_config_path": "config/week5_ml.json",
            "outputs": {"refresh_status": "week 7 results/test_cached_status.json"},
        }
        status_path = ROOT / config["outputs"]["refresh_status"]
        try:
            result = use_cached_data(config)
            self.assertEqual(result["status"], "cached_ready")
            self.assertEqual(result["network_requests"], 0)
            self.assertEqual(result["active_source"], "modeling")
        finally:
            status_path.unlink(missing_ok=True)

    def test_auto_refresh_attempts_only_once_per_target_date(self):
        with tempfile.TemporaryDirectory() as directory:
            status = Path(directory) / "status.json"
            config = {"outputs": {"refresh_status": str(status)}}
            self.assertTrue(auto_refresh_needed(config, "2026-09-01"))
            status.write_text(
                json.dumps({"status": "failed", "refresh_mode": "automatic", "target_market_date": "2026-09-01"}),
                encoding="utf-8",
            )
            self.assertFalse(auto_refresh_needed(config, "2026-09-01"))
            self.assertTrue(auto_refresh_needed(config, "2026-09-02"))
            status.write_text(
                json.dumps({"status": "cached_ready", "refresh_mode": "cached", "target_market_date": "2026-09-02"}),
                encoding="utf-8",
            )
            self.assertFalse(auto_refresh_needed(config, "2026-09-02"))

    def test_cached_source_preference_is_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "processed.csv"
            modeling = root / "modeling.csv"
            processed.write_text("date,x,raw_close\n2026-01-02,1,200\n", encoding="utf-8")
            modeling.write_text("date,x,raw_close\n2024-12-02,2,150\n", encoding="utf-8")
            config = {
                "input_path": str(processed),
                "model_dataset_path": str(modeling),
                "features": ["x"],
                "spot_column": "raw_close",
            }
            row, data_date, source = load_latest_feature_row(config, "modeling")
            self.assertEqual(data_date, "2024-12-02")
            self.assertEqual(float(row.iloc[0]["raw_close"]), 150.0)
            self.assertEqual(Path(source).name, "modeling.csv")

    def test_market_inputs_come_from_same_feature_row(self):
        row = pd.DataFrame({"raw_close": [201.5], "treasury_1y": [4.25], "dividend_yield_ttm": [0.021]})
        config = {"spot_column": "raw_close", "risk_free_rate_column": "treasury_1y", "dividend_yield_column": "dividend_yield_ttm"}
        self.assertEqual(
            market_inputs_from_feature_row(row, config),
            {"spot": 201.5, "risk_free_rate_pct": 4.25, "dividend_yield_pct": 2.1},
        )

    def test_manual_override_changes_only_market_inputs(self):
        paper = ChooserParameters(156.7, 150.0, 0.0015, 0.0233, 0.282, 0.5, 1.0)
        scenario = contract_with_market_inputs(paper, 200.0, 4.5, 1.8)
        self.assertEqual(scenario.spot, 200.0)
        self.assertAlmostEqual(scenario.risk_free_rate, 0.045)
        self.assertAlmostEqual(scenario.dividend_yield, 0.018)
        self.assertEqual((scenario.strike, scenario.choice_time, scenario.maturity), (150.0, 0.5, 1.0))


if __name__ == "__main__":
    unittest.main()
