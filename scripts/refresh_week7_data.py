"""Refresh real market inputs, rebuild Route 1 features, and save run status."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

try:
    from scripts.ml_common import PROJECT_ROOT, load_json, resolve_project_path
    from scripts.week7_app_support import missing_api_keys
except ModuleNotFoundError:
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


def run_step(script_name: str) -> dict:
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script_name)],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    output = (completed.stdout + "\n" + completed.stderr).strip()
    return {"script": script_name, "return_code": completed.returncode, "log_tail": output[-4000:]}


def refresh(config: dict, download: bool = True) -> dict:
    status_path = resolve_project_path(config["outputs"]["refresh_status"])
    started = utc_now()
    steps = ["pull_raw_data.py", "preprocess_data.py"] if download else ["preprocess_data.py"]
    running = {"status": "running", "started_at_utc": started, "requested_steps": steps}
    write_status(status_path, running)
    if download:
        missing = missing_api_keys()
        if missing:
            result = {**running, "status": "failed", "finished_at_utc": utc_now(), "error": f"Missing API keys in .env or environment: {', '.join(missing)}", "steps": []}
            write_status(status_path, result)
            return result
    records = []
    for script_name in steps:
        record = run_step(script_name)
        records.append(record)
        if record["return_code"] != 0:
            result = {**running, "status": "failed", "finished_at_utc": utc_now(), "error": f"{script_name} exited with code {record['return_code']}", "steps": records}
            write_status(status_path, result)
            return result
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    processed_path = resolve_project_path(week5["input_path"])
    result = {**running, "status": "success", "finished_at_utc": utc_now(), "latest_processed_date": latest_processed_date(processed_path), "processed_dataset": str(processed_path.relative_to(PROJECT_ROOT)), "steps": records}
    write_status(status_path, result)
    return result


def use_cached_data(config: dict) -> dict:
    """Record the repository's saved modeling dataset as the active app source."""
    status_path = resolve_project_path(config["outputs"]["refresh_status"])
    week5 = load_json(resolve_project_path(config["week5_config_path"]))
    cached_path = resolve_project_path(week5["model_dataset_path"])
    if not cached_path.exists():
        result = {"status": "failed", "finished_at_utc": utc_now(), "mode": "cached", "error": f"Cached dataset not found: {cached_path}"}
    else:
        result = {"status": "cached_ready", "finished_at_utc": utc_now(), "mode": "cached", "latest_processed_date": latest_processed_date(cached_path), "processed_dataset": str(cached_path.relative_to(PROJECT_ROOT)), "network_requests": 0}
    write_status(status_path, result)
    return result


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
