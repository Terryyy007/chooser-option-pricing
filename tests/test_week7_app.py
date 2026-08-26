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
from refresh_week7_data import latest_processed_date, refresh, use_cached_data
from week7_app_support import load_env_values, quote_route1, read_refresh_status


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
            config = {"outputs": {"refresh_status": str(status)}}
            with patch("refresh_week7_data.missing_api_keys", return_value=["FRED_API_KEY"]):
                result = refresh(config, download=True)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(read_refresh_status(status)["status"], "failed")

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
        finally:
            status_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
