"""Week 8 Streamlit research dashboard for dual chooser-option pricing."""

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
    contract_with_market_inputs,
    evaluate_model_support,
    load_latest_feature_row,
    load_route1_assets,
    market_inputs_from_feature_row,
    missing_api_keys,
    quote_dual,
    read_refresh_status,
)


ROOT = Path(__file__).resolve().parent
WEEK6_RESULTS = ROOT / "week 6 results"
WEEK7_RESULTS = ROOT / "week 7 results"
WEEK8_RESULTS = ROOT / "week 8 results"
STATUS_PATH = WEEK7_RESULTS / "data_refresh_status.json"
WEEK7_CONFIG_PATH = ROOT / "config" / "week7_analysis.json"


st.set_page_config(page_title="Chooser Option Pricing | Week 8", page_icon="📈", layout="wide")
st.title("Chooser Option Pricing - Week 8 Final Research Tool")
st.caption(
    "Current-volatility BSM and Random-Forest volatility + BSM pricing on the same valuation row. "
    "Research use only; not a tradable quote."
)

week7_config = load_json(WEEK7_CONFIG_PATH)
uncertainty = load_json(WEEK8_RESULTS / "uncertainty_calibration.json")
support = load_json(WEEK8_RESULTS / "model_support.json")
metrics = load_json(WEEK6_RESULTS / "comparative_metrics.json")
auto_refresh_enabled = os.getenv("WEEK7_AUTO_REFRESH", "1").strip().lower() not in {"0", "false", "no"}
if auto_refresh_enabled:
    with st.spinner("Checking for the latest completed market day..."):
        refresh_status = ensure_daily_refresh(week7_config)
else:
    refresh_status = read_refresh_status(STATUS_PATH)
if os.getenv("WEEK8_DEMO_REFRESH_FAILURE", "0") == "1":
    refresh_status = {
        **refresh_status,
        "status": "failed",
        "error": "Demonstration mode: upstream API unavailable; the last usable valuation row is preserved.",
    }
source_preference = str(refresh_status.get("active_source", "auto"))

try:
    week5, route1, paper_contract = load_route1_assets()
    latest, data_date, data_source = load_latest_feature_row(week5, source_preference)
except Exception as exc:
    st.error(f"Unable to load pricing assets: {exc}")
    st.stop()

with st.sidebar:
    market_inputs = market_inputs_from_feature_row(latest, week5)
    st.header("Fixed research contract")
    st.write(f"Strike: **${paper_contract.strike:,.2f}**")
    st.write(f"Choice time: **{paper_contract.choice_time:.2f} years**")
    st.write(f"Final maturity: **{paper_contract.maturity:.2f} years**")
    st.divider()
    st.header("Valuation inputs")
    manual_override = st.checkbox(
        "Manual scenario override",
        value=False,
        help="Changes spot, rate, and dividend yield for a scenario; the ML feature vector remains the selected date's observed row.",
    )
    if manual_override:
        spot = st.number_input("Spot (USD)", min_value=0.01, value=market_inputs["spot"], step=1.0)
        rate_pct = st.number_input("Risk-free rate (%)", value=market_inputs["risk_free_rate_pct"], step=0.05)
        dividend_pct = st.number_input(
            "Dividend yield (%)", min_value=0.0, value=market_inputs["dividend_yield_pct"], step=0.05
        )
    else:
        spot = market_inputs["spot"]
        rate_pct = market_inputs["risk_free_rate_pct"]
        dividend_pct = market_inputs["dividend_yield_pct"]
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
quote = quote_dual(route1, latest, week5["features"], contract, uncertainty)
support_check = evaluate_model_support(
    latest,
    support,
    overrides={week5["spot_column"]: float(spot)},
)

top1, top2, top3, top4 = st.columns(4)
top1.metric(
    "Current-vol BSM",
    f"${quote['baseline_bsm_price']:,.2f}",
    help="BSM simple chooser using the valuation row's trailing 20-day realized volatility.",
)
top2.metric(
    "Hybrid ML + BSM",
    f"${quote['hybrid_ml_bsm_price']:,.2f}",
    delta=f"{quote['price_difference']:+.2f} USD vs BSM",
    help="Random Forest forecasts future 20-day volatility; BSM retains the pricing structure.",
)
top3.metric("RF predicted volatility", f"{quote['predicted_volatility']:.2%}")
top4.metric("Market-feature date", data_date)

st.info(
    f"Historical 90th-percentile absolute-error margins: BSM ±${quote['baseline_error_margin']:.2f} "
    f"[{quote['baseline_interval'][0]:.2f}, {quote['baseline_interval'][1]:.2f}]; "
    f"Hybrid ±${quote['hybrid_error_margin']:.2f} "
    f"[{quote['hybrid_interval'][0]:.2f}, {quote['hybrid_interval'][1]:.2f}]. "
    "These are empirical Week 6 test residual bands, not confidence intervals."
)

if support_check["status"] == "out_of_distribution":
    st.warning(
        f"Out-of-distribution warning: {support_check['breach_count']} of "
        f"{support_check['checked_count']} monitored inputs fall outside the train+validation range. "
        f"The model training cutoff is {support_check['model_training_cutoff']}; prefer the BSM benchmark "
        "and treat the hybrid quote as experimental."
    )
    with st.expander("Show range breaches"):
        st.dataframe(pd.DataFrame(support_check["breaches"]), hide_index=True, width="stretch")
else:
    st.success("All monitored inputs are within the train+validation min/max support.")

overview_tab, evaluation_tab, stress_tab, data_tab = st.tabs(
    ["Quote & snapshot", "Out-of-sample evaluation", "Sensitivity & stress", "Data operations"]
)

with overview_tab:
    st.subheader("Quote context")
    st.write(
        f"{'Scenario' if manual_override else 'Market-linked'} quote using `{data_source}`. "
        f"Spot, rates, dividend yield, and the model feature vector are anchored to {data_date}; "
        "manual mode changes only the displayed market scenario inputs."
    )
    snapshot_columns = [
        name
        for name in [
            "raw_close", "vix_close", "treasury_3m", "treasury_1y", "treasury_10y",
            "realized_vol_20d", "dividend_yield_ttm", "jpm_sentiment_score", "jpm_news_count",
        ]
        if name in latest.columns
    ]
    st.dataframe(latest[["date", *snapshot_columns]], hide_index=True, width="stretch")
    st.caption(
        "The project evaluates against simulated optimal-boundary Monte Carlo labels. "
        "It does not contain observed chooser-option transactions."
    )

with evaluation_tab:
    st.subheader("Week 6 sealed chronological test")
    predictions = pd.read_csv(WEEK6_RESULTS / "test_predictions.csv", parse_dates=["date"])
    trend = predictions.set_index("date")[[
        "actual_mc_price", "baseline_current_vol_bsm_price", "route1_rf_bsm_price", "route2_gbr_price",
    ]]
    trend.columns = ["MC numerical label", "Current-vol BSM", "RF volatility + BSM", "Direct GBDT"]
    st.line_chart(trend)
    rows = []
    labels = {
        "baseline_current_vol_bsm": "Current-vol BSM",
        "route1_random_forest_plus_bsm": "RF volatility + BSM",
        "route2_gradient_boosting": "Direct Gradient Boosting",
        "oracle_future_vol_bsm_diagnostic": "Future-vol BSM oracle (diagnostic)",
    }
    for key, label in labels.items():
        values = metrics["price_metrics"][key]
        rows.append({"Model": label, "MAE": values["mae"], "RMSE": values["rmse"], "R²": values["r2"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.error(
        "Direct GBDT failure: development spot ended at $171.78 while test spot reached $250.29. "
        "The MC label ranged from $15.10 to $102.20, but GBDT predictions plateaued between "
        "$18.83 and $26.38 because tree leaves do not extrapolate price levels."
    )

with stress_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("One-at-a-time sensitivity")
        ranking_path = WEEK7_RESULTS / "sensitivity_summary.csv"
        if ranking_path.exists():
            ranking = pd.read_csv(ranking_path)
            st.bar_chart(ranking.head(12).set_index("feature")["maximum_absolute_price_change"])
            st.dataframe(ranking.head(12), hide_index=True, width="stretch")
    with right:
        st.subheader("Historical worst-case performance")
        summary_path = WEEK7_RESULTS / "worst_case_summary.csv"
        detail_path = WEEK7_RESULTS / "worst_case_analysis.csv"
        if summary_path.exists() and detail_path.exists():
            worst_case_summary = pd.read_csv(summary_path)
            worst_case = pd.read_csv(detail_path)
            chart = worst_case_summary.set_index("group")[["route1_price_mae", "baseline_price_mae"]]
            chart.columns = ["RF + BSM MAE", "Current-vol BSM MAE"]
            st.bar_chart(chart)
            st.dataframe(
                worst_case_summary[[
                    "group", "observations", "events", "route1_price_mae", "baseline_price_mae",
                    "route1_price_mae_improvement_pct",
                ]], hide_index=True, width="stretch",
            )
            evaluated = worst_case.loc[worst_case["evaluation_status"] == "evaluated"]
            st.caption(f"{len(evaluated)} leakage-safe historical stress dates; the main weakness is abrupt volatility spikes.")

with data_tab:
    st.subheader("Latest-completed-market-date refresh")
    st.write(
        "The application attempts at most one automatic refresh per completed market date and preserves "
        "the latest usable dataset when an upstream API fails."
    )
    target_date = refresh_status.get("target_market_date")
    if refresh_status.get("status") == "failed":
        st.warning(f"Daily refresh failed; using the most recent available data. {refresh_status.get('error', '')}")
    elif target_date and data_date < str(target_date):
        st.warning(f"Upstream data for {target_date} is incomplete; using {data_date}.")
    missing = missing_api_keys()
    if missing:
        st.warning("Live refresh requires project API keys. Missing: " + ", ".join(missing))
    if st.button("Refresh market data and rebuild features", disabled=bool(missing), type="primary"):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "refresh_week7_data.py")], cwd=ROOT,
            capture_output=True, text=True,
        )
        if completed.returncode == 0:
            st.success("Refresh completed. Reloading the dashboard.")
            st.rerun()
        else:
            st.error("Refresh failed. The last usable dataset remains active.")
    if st.button("Use cached real-market dataset"):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "refresh_week7_data.py"), "--use-cached"], cwd=ROOT,
            capture_output=True, text=True,
        )
        if completed.returncode == 0:
            st.success("Cached dataset selected.")
            st.rerun()
        else:
            st.error("Unable to select the cached dataset.")
    st.json(read_refresh_status(STATUS_PATH))

st.divider()
st.caption(
    "Research prototype only. Historical error bands are descriptive, model support can drift, and the "
    "Monte Carlo target is not an observed market transaction price."
)
