"""Week 7 Streamlit prototype for Route 1 chooser-option pricing."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from scripts.ml_common import load_json
from scripts.refresh_week7_data import ensure_daily_refresh
from scripts.week7_app_support import (
    load_latest_feature_row,
    load_route1_assets,
    market_inputs_from_feature_row,
    contract_with_market_inputs,
    missing_api_keys,
    quote_route1,
    read_refresh_status,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "week 7 results"
STATUS_PATH = RESULTS / "data_refresh_status.json"
WEEK7_CONFIG_PATH = ROOT / "config" / "week7_analysis.json"


st.set_page_config(page_title="Chooser Option Pricing", page_icon="📈", layout="wide")
st.title("Chooser Option Pricing - Week 7 Prototype")
st.caption("Latest completed daily market data + Week 6 Route 1 volatility forecast + BSM simple chooser. Research use only.")

week7_config = load_json(WEEK7_CONFIG_PATH)
auto_refresh_enabled = os.getenv("WEEK7_AUTO_REFRESH", "1").strip().lower() not in {"0", "false", "no"}
if auto_refresh_enabled:
    with st.spinner("Checking for the latest completed market day..."):
        refresh_status = ensure_daily_refresh(week7_config)
else:
    refresh_status = read_refresh_status(STATUS_PATH)
source_preference = str(refresh_status.get("active_source", "auto"))

try:
    week5, route1, paper_contract = load_route1_assets()
    latest, data_date, data_source = load_latest_feature_row(week5, source_preference)
except Exception as exc:
    st.error(f"Unable to load pricing assets: {exc}")
    st.stop()

with st.sidebar:
    market_inputs = market_inputs_from_feature_row(latest, week5)
    market_spot = market_inputs["spot"]
    market_rate_pct = market_inputs["risk_free_rate_pct"]
    market_dividend_pct = market_inputs["dividend_yield_pct"]
    st.header("Fixed paper contract")
    st.write(f"Strike: **${paper_contract.strike:,.2f}**")
    st.write(f"Choice time: **{paper_contract.choice_time:.2f} years**")
    st.write(f"Final maturity: **{paper_contract.maturity:.2f} years**")
    st.divider()
    st.header("Market inputs")
    manual_override = st.checkbox("Manual override", value=False, help="Override valuation-date market inputs for a scenario quote.")
    if manual_override:
        spot = st.number_input("Spot (USD)", min_value=0.01, value=market_spot, step=1.0)
        rate_pct = st.number_input("Risk-free rate (%)", value=market_rate_pct, step=0.05)
        dividend_pct = st.number_input("Dividend yield (%)", min_value=0.0, value=market_dividend_pct, step=0.05)
    else:
        spot, rate_pct, dividend_pct = market_spot, market_rate_pct, market_dividend_pct
        st.metric("Spot", f"${spot:,.2f}")
        st.metric("1Y Treasury rate", f"{rate_pct:.3f}%")
        st.metric("Dividend yield", f"{dividend_pct:.3f}%")

contract = contract_with_market_inputs(
    paper_contract,
    spot,
    rate_pct,
    dividend_pct,
    float(week5["risk_free_rate_divisor"]),
)
quote = quote_route1(route1, latest, week5["features"], contract)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Scenario chooser price" if manual_override else "Market-linked chooser price", f"${quote['option_price']:,.2f}")
col2.metric("Predicted 20-day volatility", f"{quote['predicted_volatility']:.2%}")
col3.metric("Market-feature date", data_date)
col4.metric("Feature source", "Refreshed" if "processed" in data_source.replace("\\", "/") else "Saved model data")
st.caption(f"Valuation uses one complete row from `{data_source}`. Spot, rate, dividend yield, and model features share the {data_date} timestamp.")
target_date = refresh_status.get("target_market_date")
if refresh_status.get("status") == "failed":
    st.warning(f"Daily refresh failed; using the most recent available data. {refresh_status.get('error', '')}")
elif target_date and data_date < str(target_date):
    st.warning(f"Upstream data for {target_date} is not complete; using the latest complete valuation row dated {data_date}.")

st.subheader("Latest market snapshot")
snapshot_columns = [name for name in ["raw_close", "vix_close", "treasury_3m", "treasury_1y", "treasury_10y", "realized_vol_20d", "dividend_yield_ttm", "jpm_sentiment_score", "jpm_news_count"] if name in latest.columns]
st.dataframe(latest[["date", *snapshot_columns]], hide_index=True, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("One-at-a-time sensitivity ranking")
    ranking_path = RESULTS / "sensitivity_summary.csv"
    if ranking_path.exists():
        ranking = pd.read_csv(ranking_path)
        st.bar_chart(ranking.head(12).set_index("feature")["maximum_absolute_price_change"])
        st.dataframe(ranking.head(12), hide_index=True, width="stretch")
    else:
        st.info("Run `python scripts/analyze_week7.py` to create sensitivity results.")
with right:
    st.subheader("Historical worst-case performance")
    worst_case_summary_path = RESULTS / "worst_case_summary.csv"
    worst_case_path = RESULTS / "worst_case_analysis.csv"
    if worst_case_summary_path.exists() and worst_case_path.exists():
        worst_case_summary = pd.read_csv(worst_case_summary_path)
        worst_case = pd.read_csv(worst_case_path)
        chart = worst_case_summary.set_index("group")[["route1_price_mae", "baseline_price_mae"]]
        chart.columns = ["Route 1 price MAE", "Current-vol BSM price MAE"]
        st.bar_chart(chart)
        display_columns = [
            "group",
            "observations",
            "events",
            "route1_price_mae",
            "baseline_price_mae",
            "route1_price_mae_improvement_pct",
        ]
        st.dataframe(worst_case_summary[display_columns], hide_index=True, width="stretch")
        evaluated = worst_case.loc[worst_case["evaluation_status"] == "evaluated"]
        st.caption(
            f"{len(evaluated)} leakage-safe historical dates; VIX 5-day rise >=50% or "
            "1Y Treasury rise >=200 bp from its trailing 126-trading-day low."
        )
    else:
        st.info("Run `python scripts/analyze_week7.py` to create historical worst-case results.")

st.subheader("Real-data integration")
st.info("The dashboard automatically checks once per completed market date. Manual refresh remains available below.")
missing = missing_api_keys()
if missing:
    st.warning("Live refresh requires a project `.env` file. Missing: " + ", ".join(missing))
    st.code("Copy-Item .env.example .env\n# Then fill any placeholder API key in .env", language="powershell")
if st.button("Refresh market data and rebuild features", disabled=bool(missing), type="primary"):
    with st.spinner("Downloading market data and rebuilding features..."):
        completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "refresh_week7_data.py")], cwd=ROOT, capture_output=True, text=True)
    if completed.returncode == 0:
        st.success("Refresh completed. Reloading the dashboard.")
        st.rerun()
    else:
        st.error("Refresh failed. See the status and log below.")

if st.button("Use cached real-market dataset"):
    completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "refresh_week7_data.py"), "--use-cached"], cwd=ROOT, capture_output=True, text=True)
    if completed.returncode == 0:
        st.success("Cached dataset selected.")
        st.rerun()
    else:
        st.error("Unable to select the cached dataset.")

st.json(read_refresh_status(STATUS_PATH))
