"""Refresh real market inputs, rebuild Route 1 features, and save run status."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

try:
    from scripts.date_utils import resolve_data_end_date
    from scripts.ml_common import PROJECT_ROOT, load_json, resolve_project_path
    from scripts.week7_app_support import missing_api_keys
except ModuleNotFoundError:
    from date_utils import resolve_data_end_date
    from ml_common import PROJECT_ROOT, load_json, resolve_project_path
    from week7_app_support import missing_api_keys


DEFAULT_CONFIG = PROJECT_ROOT / "config" / "week7_analysis.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(path: Path, payload: dict) -> None:
    """Atomically replace the status file so the UI never reads partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def latest_processed_date(path: Path) -> str | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=["date"])
    dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    return dates.max().date().isoformat() if not dates.empty else None


def run_step(script_name: str, target_market_date: str | None = None) -> dict:
    child_environment = os.environ.copy()
    if target_market_date:
        child_environment["DATA_END_DATE"] = target_market_date
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script_name)],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
        env=child_environment,
    )
    output = (completed.stdout + "\n" + completed.stderr).strip()
    return {"script": script_name, "return_code": completed.returncode, "log_tail": output[-4000:]}


def _read_status(path: Path) -> dict:
    if not path.exists():
        return {"status": "never_run"}
    return json.loads(path.read_text(encoding="utf-8"))


def _fallback_source(config: dict) -> str:
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    processed = resolve_project_path(week5["input_path"])
    return "processed" if processed.exists() else "modeling"


def _valuation_date_for_source(config: dict, source_name: str) -> str | None:
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    key = "input_path" if source_name == "processed" else "model_dataset_path"
    return latest_processed_date(resolve_project_path(week5[key]))


def _source_label(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def refresh(
    config: dict,
    download: bool = True,
    refresh_mode: str = "manual",
    target_market_date: str | None = None,
) -> dict:
    status_path = resolve_project_path(config["outputs"]["refresh_status"])
    started = utc_now()
    target = target_market_date or resolve_data_end_date().isoformat()
    steps = ["pull_raw_data.py", "preprocess_data.py"] if download else ["preprocess_data.py"]
    running = {
        "status": "running",
        "started_at_utc": started,
        "attempted_at_utc": started,
        "refresh_mode": refresh_mode,
        "target_market_date": target,
        "requested_steps": steps,
    }
    write_status(status_path, running)
    if download:
        missing = missing_api_keys()
        if missing:
            fallback_source = _fallback_source(config)
            result = {
                **running,
                "status": "failed",
                "finished_at_utc": utc_now(),
                "active_source": fallback_source,
                "actual_valuation_date": _valuation_date_for_source(config, fallback_source),
                "error": f"Missing API keys in .env or environment: {', '.join(missing)}",
                "steps": [],
            }
            write_status(status_path, result)
            return result
    records = []
    for script_name in steps:
        record = run_step(script_name, target)
        records.append(record)
        if record["return_code"] != 0:
            fallback_source = _fallback_source(config)
            result = {
                **running,
                "status": "failed",
                "finished_at_utc": utc_now(),
                "active_source": fallback_source,
                "actual_valuation_date": _valuation_date_for_source(config, fallback_source),
                "error": f"{script_name} exited with code {record['return_code']}",
                "steps": records,
            }
            write_status(status_path, result)
            return result
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    processed_path = resolve_project_path(week5["input_path"])
    result = {
        **running,
        "status": "success",
        "finished_at_utc": utc_now(),
        "active_source": "processed",
        "latest_processed_date": latest_processed_date(processed_path),
        "actual_valuation_date": latest_processed_date(processed_path),
        "processed_dataset": _source_label(processed_path),
        "steps": records,
    }
    write_status(status_path, result)
    return result


def use_cached_data(config: dict) -> dict:
    """Record the repository's saved modeling dataset as the active app source."""
    status_path = resolve_project_path(config["outputs"]["refresh_status"])
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    cached_path = resolve_project_path(week5["model_dataset_path"])
    attempted = utc_now()
    target = resolve_data_end_date().isoformat()
    if not cached_path.exists():
        fallback_source = _fallback_source(config)
        result = {"status": "failed", "attempted_at_utc": attempted, "finished_at_utc": utc_now(), "refresh_mode": "cached", "target_market_date": target, "active_source": fallback_source, "actual_valuation_date": _valuation_date_for_source(config, fallback_source), "error": f"Cached dataset not found: {cached_path}"}
    else:
        valuation_date = latest_processed_date(cached_path)
        result = {"status": "cached_ready", "attempted_at_utc": attempted, "finished_at_utc": utc_now(), "refresh_mode": "cached", "target_market_date": target, "active_source": "modeling", "latest_processed_date": valuation_date, "actual_valuation_date": valuation_date, "processed_dataset": _source_label(cached_path), "network_requests": 0, "steps": []}
    write_status(status_path, result)
    return result


def auto_refresh_needed(config: dict, target_market_date: str | None = None) -> bool:
    """Return whether this target market date has not yet had an automatic attempt."""
    status_path = resolve_project_path(config["outputs"]["refresh_status"])
    target = target_market_date or resolve_data_end_date().isoformat()
    status = _read_status(status_path)
    return not (
        status.get("target_market_date") == target
        and status.get("status") in {"running", "success", "failed", "cached_ready"}
    )


def ensure_daily_refresh(config: dict, target_market_date: str | None = None) -> dict:
    """Attempt at most one automatic refresh for each completed market date."""
    status_path = resolve_project_path(config["outputs"]["refresh_status"])
    target = target_market_date or resolve_data_end_date().isoformat()
    if not auto_refresh_needed(config, target):
        return _read_status(status_path)
    return refresh(config, download=True, refresh_mode="automatic", target_market_date=target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--skip-download", action="store_true", help="Rebuild processed features from existing raw files")
    parser.add_argument("--use-cached", action="store_true", help="Use the saved modeling dataset without API requests")
    args = parser.parse_args()
    config = load_json(args.config)
    result = use_cached_data(config) if args.use_cached else refresh(config, download=not args.skip_download)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] in {"success", "cached_ready"} else 1)


if __name__ == "__main__":
    main()
