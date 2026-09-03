from __future__ import annotations

import os
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo


NEW_YORK = ZoneInfo("America/New_York")
LATEST_WEEK_SENTINEL = "latest_completed_week"
LATEST_TRADING_DAY_SENTINEL = "latest_completed_trading_day"


def latest_completed_trading_day(now: datetime | None = None) -> date:
    """Return the latest fully completed US-market weekday.

    Upstream daily data is treated as complete after 18:00 New York time.
    Exchange holidays are resolved by the data sources: a request may target a
    holiday, while preprocessing selects the latest actual complete row.
    """
    if now is None:
        local_now = datetime.now(NEW_YORK)
    elif now.tzinfo is None:
        local_now = now.replace(tzinfo=NEW_YORK)
    else:
        local_now = now.astimezone(NEW_YORK)

    candidate = local_now.date()
    if local_now.weekday() >= 5 or local_now.time() < time(hour=18):
        candidate -= timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def latest_completed_week_end(now: datetime | None = None) -> date:
    """Return the Friday ending the latest fully completed market week.

    A Friday is considered complete after 18:00 New York time, leaving a buffer
    after the US equity close for upstream daily data to become available.
    """
    if now is None:
        local_now = datetime.now(NEW_YORK)
    elif now.tzinfo is None:
        local_now = now.replace(tzinfo=NEW_YORK)
    else:
        local_now = now.astimezone(NEW_YORK)

    days_since_friday = (local_now.weekday() - 4) % 7
    candidate = local_now.date() - timedelta(days=days_since_friday)
    if local_now.weekday() == 4 and local_now.time() < time(hour=18):
        candidate -= timedelta(days=7)
    return candidate


def resolve_data_start_date(config_value: str) -> date:
    raw_value = os.getenv("DATA_START_DATE", config_value).strip()
    try:
        return date.fromisoformat(raw_value)
    except ValueError as exc:
        raise ValueError(f"Invalid DATA_START_DATE: {raw_value!r}") from exc


def resolve_data_end_date(
    config_value: str = LATEST_TRADING_DAY_SENTINEL, now: datetime | None = None
) -> date:
    raw_value = os.getenv("DATA_END_DATE", config_value).strip()
    if raw_value in {LATEST_TRADING_DAY_SENTINEL, LATEST_WEEK_SENTINEL}:
        return latest_completed_trading_day(now)
    try:
        return date.fromisoformat(raw_value)
    except ValueError as exc:
        raise ValueError(
            "DATA_END_DATE must be an ISO date, "
            f"{LATEST_TRADING_DAY_SENTINEL!r}, or {LATEST_WEEK_SENTINEL!r}; "
            f"got {raw_value!r}"
        ) from exc
