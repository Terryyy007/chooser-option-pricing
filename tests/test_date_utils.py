from __future__ import annotations

import os
import unittest
from datetime import date, datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from scripts.date_utils import latest_completed_trading_day, resolve_data_end_date


NEW_YORK = ZoneInfo("America/New_York")


class DateUtilsTests(unittest.TestCase):
    def test_monday_before_cutoff_uses_previous_friday(self) -> None:
        now = datetime(2026, 7, 20, 2, 0, tzinfo=NEW_YORK)
        self.assertEqual(latest_completed_trading_day(now), date(2026, 7, 17))

    def test_tuesday_before_cutoff_uses_monday(self) -> None:
        now = datetime(2026, 7, 21, 17, 59, tzinfo=NEW_YORK)
        self.assertEqual(latest_completed_trading_day(now), date(2026, 7, 20))

    def test_weekday_after_cutoff_uses_current_day(self) -> None:
        now = datetime(2026, 7, 21, 18, 1, tzinfo=NEW_YORK)
        self.assertEqual(latest_completed_trading_day(now), date(2026, 7, 21))

    def test_weekend_uses_friday(self) -> None:
        now = datetime(2026, 7, 19, 20, 0, tzinfo=NEW_YORK)
        self.assertEqual(latest_completed_trading_day(now), date(2026, 7, 17))

    def test_legacy_week_sentinel_uses_new_daily_policy(self) -> None:
        now = datetime(2026, 7, 21, 18, 1, tzinfo=NEW_YORK)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_data_end_date("latest_completed_week", now), date(2026, 7, 21))

    def test_explicit_environment_override_is_reproducible(self) -> None:
        with patch.dict(os.environ, {"DATA_END_DATE": "2024-12-31"}):
            self.assertEqual(
                resolve_data_end_date("latest_completed_week"),
                date(2024, 12, 31),
            )


if __name__ == "__main__":
    unittest.main()
