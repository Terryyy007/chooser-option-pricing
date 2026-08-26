"""Week 7 Streamlit prototype for Route 1 chooser-option pricing."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from scripts.week7_app_support import (
    load_latest_feature_row,
    load_route1_assets,
    missing_api_keys,
    quote_route1,
    read_refresh_status,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "week 7 results"
STATUS_PATH = RESULTS / "data_refresh_status.json"


st.set_page_config(page_title="Chooser Option Pricing", page_icon="📈", layout="wide")
st.title("Chooser Option Pricing - Week 7 Prototype")
st.caption("Week 6 Route 1 volatility forecast + BSM simple chooser. Research use only; not a tradable quote.")

try:
    week5, route1, paper_contract = load_route1_assets()
    latest, data_date, data_source = load_latest_feature_row(week5)
except Exception as exc:
    st.error(f"Unable to load pricing assets: {exc}")
    st.stop()

with st.sidebar:
    st.header("Contract inputs")
    st.caption("Defaults reproduce the paper contract.")
    spot = st.number_input("Spot (USD)", min_value=0.01, value=float(paper_contract.spot), step=1.0)
    strike = st.number_input("Strike (USD)", min_value=0.01, value=float(paper_contract.strike), step=1.0)
    rate_pct = st.number_input("Risk-free rate (%)", value=float(paper_contract.risk_free_rate * 100), step=0.05)
    dividend_pct = st.number_input("Dividend yield (%)", min_value=0.0, value=float(paper_contract.dividend_yield * 100), step=0.05)
    maturity = st.number_input("Final maturity (years)", min_value=0.02, value=float(paper_contract.maturity), step=0.05)
    choice_time = st.number_input("Choice time (years)", min_value=0.01, max_value=max(0.01, maturity - 0.01), value=min(float(paper_contract.choice_time), maturity - 0.01), step=0.05)

contract = replace(paper_contract, spot=spot, strike=strike, risk_free_rate=rate_pct / 100.0, dividend_yield=dividend_pct / 100.0, maturity=maturity, choice_time=choice_time)
quote = quote_route1(route1, latest, week5["features"], contract)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Route 1 chooser price", f"${quote['option_price']:,.2f}")
col2.metric("Predicted 20-day volatility", f"{quote['predicted_volatility']:.2%}")
col3.metric("Market-feature date", data_date)
col4.metric("Feature source", "Refreshed" if data_source.startswith("data/processed") else "Saved model data")
st.caption(f"Loaded feature row from `{data_source}`. Contract spot is user-controlled and defaults to the paper value.")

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
    st.subheader("Joint stress test")
    stress_path = RESULTS / "stress_test.csv"
    if stress_path.exists():
        stress = pd.read_csv(stress_path)
        st.bar_chart(stress.set_index("scenario")["option_price"])
        st.dataframe(stress, hide_index=True, width="stretch")
    else:
        st.info("Run `python scripts/analyze_week7.py` to create stress results.")

st.subheader("Real-data integration")
st.info("The dashboard currently uses cached historical real-market data by default. Live API refresh is optional.")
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

status = read_refresh_status(STATUS_PATH)
st.json(status)
