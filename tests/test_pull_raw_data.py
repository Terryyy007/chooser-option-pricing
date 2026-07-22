import unittest
from unittest.mock import patch

import pandas as pd

from scripts import pull_raw_data


class PullRawDataTests(unittest.TestCase):
    def test_adjacent_news_coverage_intervals_are_merged(self) -> None:
        merged = pull_raw_data.merge_date_intervals(
            [
                {"start": "2026-07-04", "end": "2026-07-10"},
                {"start": "2026-07-11", "end": "2026-07-17"},
            ]
        )
        self.assertEqual(
            merged, [{"start": "2026-07-04", "end": "2026-07-17"}]
        )

    def test_price_download_falls_back_and_returns_saved_frames(self) -> None:
        raw = pd.DataFrame({"date": ["2026-07-17"], "close": [100.0]})
        adjusted = pd.DataFrame({"date": ["2026-07-17"], "close": [99.0]})

        with (
            patch.object(
                pull_raw_data,
                "fetch_jpm_prices_from_efinance",
                side_effect=RuntimeError("unavailable"),
            ),
            patch.object(pull_raw_data, "fetch_jpm_prices_from_yahoo") as yahoo,
            patch.object(
                pull_raw_data.pd, "read_csv", side_effect=[raw, adjusted]
            ),
        ):
            returned_raw, returned_adjusted = pull_raw_data.fetch_jpm_prices()

        yahoo.assert_called_once_with()
        self.assertTrue(returned_raw.equals(raw))
        self.assertTrue(returned_adjusted.equals(adjusted))
        self.assertEqual(
            pull_raw_data.PRICE_SOURCE_USED, "Yahoo Finance chart fallback"
        )


if __name__ == "__main__":
    unittest.main()
