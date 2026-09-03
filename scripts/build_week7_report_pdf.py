"""Build the polished Week 7 weekly report PDF."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "week7_weekly_report.pdf"
PLOTS = ROOT / "week 7 results" / "plots"
RESULTS = ROOT / "week 7 results"

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#2F75B5")
LIGHT_BLUE = colors.HexColor("#D9EAF7")
PALE = colors.HexColor("#F5F8FB")
GREEN = colors.HexColor("#2E7D32")
GRAY = colors.HexColor("#5B6573")


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25, leading=29, textColor=NAVY, alignment=TA_LEFT, spaceAfter=12))
styles.add(ParagraphStyle(name="Subtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=16, textColor=GRAY, spaceAfter=18))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY, spaceBefore=5, spaceAfter=10))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=6))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=14, textColor=colors.HexColor("#263238"), spaceAfter=7))
styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.7, leading=10, textColor=colors.HexColor("#263238")))
styles.add(ParagraphStyle(name="TableHead", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=7.8, leading=10, textColor=colors.white))
styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.5, leading=10, textColor=colors.HexColor("#263238")))
styles.add(ParagraphStyle(name="Metric", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=16, leading=18, textColor=NAVY, alignment=TA_CENTER))
styles.add(ParagraphStyle(name="MetricLabel", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.5, leading=10, textColor=GRAY, alignment=TA_CENTER))


def P(text: str, style: str = "Bodyx") -> Paragraph:
    return Paragraph(text, styles[style])


def bullet(text: str) -> Paragraph:
    return Paragraph(f"<bullet>&bull;</bullet>{text}", ParagraphStyle(name=f"bullet-{hash(text)}", parent=styles["Bodyx"], leftIndent=14, firstLineIndent=-8, bulletIndent=2, spaceAfter=4))


def header_footer(canvas, doc) -> None:
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(colors.HexColor("#C7D3E0"))
    canvas.setLineWidth(0.6)
    canvas.line(0.65 * inch, height - 0.48 * inch, width - 0.65 * inch, height - 0.48 * inch)
    canvas.setFillColor(GRAY)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(0.65 * inch, height - 0.37 * inch, "Advanced Chooser Option Pricing Model")
    canvas.drawRightString(width - 0.65 * inch, height - 0.37 * inch, "Week 7 Weekly Report")
    canvas.line(0.65 * inch, 0.48 * inch, width - 0.65 * inch, 0.48 * inch)
    canvas.drawString(0.65 * inch, 0.31 * inch, "Quantitative Research & Trading | Research prototype")
    canvas.drawRightString(width - 0.65 * inch, 0.31 * inch, f"Page {doc.page}")
    canvas.restoreState()


def metric_card(value: str, label: str) -> Table:
    card = Table([[P(value, "Metric")], [P(label, "MetricLabel")]], colWidths=[1.55 * inch], rowHeights=[0.34 * inch, 0.32 * inch])
    card.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#BDD2E5")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return card


def delivery_table() -> LongTable:
    rows = [
        ["PDF requirement", "Status", "Delivered location"],
        ["Extended sensitivity analysis", "Complete", "scripts/analyze_week7.py\nconfig/week7_analysis.json"],
        ["New-feature impact quantification", "Complete", "week 7 results/sensitivity_analysis.csv\nweek 7 results/sensitivity_summary.csv"],
        ["Historical 50% volatility / 200 bp rate tests", "Complete", "week 7 results/worst_case_analysis.csv\nweek 7 results/worst_case_summary.csv"],
        ["Comprehensive sensitivity report", "Complete", "docs/week7_sensitivity_and_worst_case_report.md"],
        ["Pricing tool prototype", "Complete", "app.py\nscripts/week7_app_support.py"],
        ["Basic UI and functionality", "Complete", "Route 1 quote, market snapshot, sensitivity and historical worst-case panels"],
        ["Real-data integration and auto-update", "Complete", "scripts/refresh_week7_data.py\nStreamlit refresh controls"],
        ["Refresh status and diagnostics", "Complete", "week 7 results/data_refresh_status.json"],
        ["Tool and integration documentation", "Complete", "docs/week7_tool_and_data_integration.md"],
    ]
    data = [[P(cell, "TableHead") for cell in rows[0]]]
    for row in rows[1:]:
        data.append([P(str(row[0]), "TableCell"), P(f"<font color='#2E7D32'><b>{row[1]}</b></font>", "TableCell"), P(str(row[2]).replace("\n", "<br/>"), "TableCell")])
    table = LongTable(data, colWidths=[2.05 * inch, 0.75 * inch, 3.85 * inch], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#C7D3E0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def build() -> Path:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    worst_case = pd.read_csv(RESULTS / "worst_case_summary.csv").set_index("group")
    overall = worst_case.loc["all_worst_case_dates"]
    volatility = worst_case.loc["volatility_spike"]
    rate = worst_case.loc["rate_spike"]
    doc = BaseDocTemplate(str(OUTPUT), pagesize=letter, leftMargin=0.68 * inch, rightMargin=0.68 * inch, topMargin=0.66 * inch, bottomMargin=0.62 * inch, title="Week 7 Weekly Report", author="Chooser Option Pricing Project")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, leftPadding=0, rightPadding=0, topPadding=0.08 * inch, bottomPadding=0.05 * inch)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPageEnd=header_footer)])

    story = [Spacer(1, 0.22 * inch), P("WEEK 7 | WEEKLY REPORT", "Subtitle"), P("Advanced Analysis, Streamlit Tool,<br/>and Daily Data Integration", "ReportTitle"), P("Advanced Chooser Option Pricing Model with Real-World Data & Machine Learning<br/><b>Reporting date:</b> September 2, 2026", "Subtitle")]
    status = Table([[P("STATUS", "TableHead"), P("COMPLETE", "TableHead")]], colWidths=[1.0 * inch, 1.1 * inch], rowHeights=[0.33 * inch])
    status.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), NAVY), ("BACKGROUND", (1, 0), (1, 0), GREEN), ("BOX", (0, 0), (-1, -1), 0.5, colors.white), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [status, Spacer(1, 0.25 * inch), P("Executive summary", "H1x"), P("Week 7 combines controlled Route 1 input sensitivity with a leakage-safe historical worst-case evaluation. Genuine stress dates are selected from observed VIX and Treasury data. The Week 6 selected Random Forest structure and tuned parameters are then evaluated with monthly expanding-window refits, rather than using a final model that has already seen the COVID period."), Spacer(1, 0.08 * inch)]
    metrics = Table([[metric_card("153", "Eligible worst-case dates"), metric_card("11", "Historical event groups"), metric_card(f"{volatility['route1_price_mae_improvement_pct']:+.2f}%", "Route 1 MAE change: vol spikes"), metric_card(f"{rate['route1_price_mae_improvement_pct']:+.2f}%", "Route 1 MAE change: rate spikes")]], colWidths=[1.62 * inch] * 4)
    metrics.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    story += [metrics, Spacer(1, 0.2 * inch), P("Scope and interpretation", "H2x"), bullet("Sensitivity retains the saved Week 6 final Route 1 model and the fixed paper contract."), bullet("Historical evaluation locks the selected Route 1 architecture and hyperparameters but refits only on data available before each event month."), bullet("The current-volatility BSM model is the deployable comparison baseline."), bullet("The price target is the project's Monte Carlo numerical label, not an observed chooser-option transaction."), PageBreak()]

    story += [Spacer(1, 0.28 * inch), P("1. Work completed", "H1x")]
    completed = [
        "Retained the saved Week 6 final Route 1 model for the one-at-a-time sensitivity experiment.",
        "Built a development-only median feature baseline and tested all 24 Route 1 inputs one at a time at P10, P25, P50, P75, and P90.",
        "Recorded both predicted-volatility and final chooser-price changes for every controlled input scenario.",
        "Filtered real dates where VIX rose at least 50% in five trading days or the 1-year Treasury yield rose at least 200 bp from its trailing 126-day low.",
        "Evaluated the selected Route 1 design with monthly expanding-window refits, a 20-day purge gap, and at least 252 prior observations.",
        "Produced detailed CSVs, rankings, charts, JSON summaries, methodology documentation, and automated tests.",
        "Built a Streamlit prototype with a fixed rolling paper contract, Route 1 pricing, sensitivity ranking, and historical worst-case panels.",
        "Integrated a once-per-target-date automatic refresh plus a manual force-refresh control using the existing download and preprocessing pipeline.",
        "Bound spot, 1-year Treasury rate, dividend yield, and all model features to one latest complete valuation row, with an opt-in market-scenario override.",
        "Added real cached-source selection, stale-data fallback, API preflight checks, atomic status updates, target/valuation dates, and captured log summaries.",
    ]
    story += [bullet(item) for item in completed]
    story += [Spacer(1, 0.1 * inch), P("2. Main findings", "H1x"), P(f"Across <b>{int(overall['observations'])}</b> eligible historical worst-case dates, Route 1 price MAE is <b>{overall['route1_price_mae']:.4f}</b> versus <b>{overall['baseline_price_mae']:.4f}</b> for current-vol BSM. Route 1 improves MAE by <b>{rate['route1_price_mae_improvement_pct']:.2f}%</b> on rate-spike dates but deteriorates it by <b>{abs(volatility['route1_price_mae_improvement_pct']):.2f}%</b> on abrupt volatility-spike dates."), P("Across the unchanged P10-P90 sensitivity tests, the largest fitted price effects come from <b>treasury_1y</b>, <b>vix_close</b>, <b>treasury_10y</b>, <b>dividend_yield_ttm</b>, and <b>treasury_3m</b>."), Spacer(1, 0.12 * inch)]
    ranking = PLOTS / "sensitivity_ranking.png"
    if ranking.exists():
        story += [Image(str(ranking), width=4.55 * inch, height=3.19 * inch), Spacer(1, 0.03 * inch), P("Figure 1. Route 1 one-at-a-time sensitivity ranking over development-set P10-P90 inputs.", "Smallx")]
    story += [PageBreak(), P("3. Historical worst-case performance", "H1x"), P("The historical filter identifies the COVID volatility shock, the 2022 rate-hiking period, and the August 2024 volatility event without hard-coding calendar dates. Of 155 filtered dates, 153 have enough prior history for walk-forward evaluation; two October 2018 dates remain in the detail file with an exclusion reason."), Spacer(1, 0.08 * inch)]
    worst_case_data = [
        [P("Historical group", "TableHead"), P("Dates", "TableHead"), P("Route 1 MAE", "TableHead"), P("Baseline MAE", "TableHead"), P("Improvement", "TableHead")],
        [P("All worst-case dates", "TableCell"), P(str(int(overall["observations"])), "TableCell"), P(f"{overall['route1_price_mae']:.4f}", "TableCell"), P(f"{overall['baseline_price_mae']:.4f}", "TableCell"), P(f"{overall['route1_price_mae_improvement_pct']:+.2f}%", "TableCell")],
        [P("Volatility spikes", "TableCell"), P(str(int(volatility["observations"])), "TableCell"), P(f"{volatility['route1_price_mae']:.4f}", "TableCell"), P(f"{volatility['baseline_price_mae']:.4f}", "TableCell"), P(f"{volatility['route1_price_mae_improvement_pct']:+.2f}%", "TableCell")],
        [P("Rate spikes", "TableCell"), P(str(int(rate["observations"])), "TableCell"), P(f"{rate['route1_price_mae']:.4f}", "TableCell"), P(f"{rate['baseline_price_mae']:.4f}", "TableCell"), P(f"{rate['route1_price_mae_improvement_pct']:+.2f}%", "TableCell")],
    ]
    worst_case_table = Table(worst_case_data, colWidths=[2.1 * inch, 0.65 * inch, 1.25 * inch, 1.25 * inch, 1.1 * inch])
    worst_case_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D3E0")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [worst_case_table, Spacer(1, 0.18 * inch)]
    worst_case_image = PLOTS / "worst_case_performance.png"
    if worst_case_image.exists():
        story += [Image(str(worst_case_image), width=5.7 * inch, height=4.28 * inch), P("Figure 2. Walk-forward Route 1 and current-vol BSM prices against Monte Carlo labels on genuine historical stress dates.", "Smallx")]
    story += [Spacer(1, 0.12 * inch), P("Interpretation", "H2x"), P("Route 1 handles the gradual rate regime better than the baseline, but it does not react quickly enough to abrupt volatility transitions. The volatility-spike result is the central model failure mode revealed by this analysis."), PageBreak()]

    story += [P("4. Tool and data integration", "H1x"), P("The Streamlit prototype displays the current Route 1 quote, market snapshot, sensitivity ranking, and historical worst-case MAE comparison. The standardized rolling paper contract is fixed at <b>K=150</b>, <b>T1=0.5</b>, and <b>T2=1.0</b>. Manual override changes only spot, rate, and dividend yield and labels the output as a scenario quote."), P("On the first app run for each target date, the daily workflow attempts one refresh through the latest completed New York market weekday. The newest complete processed row supplies spot, 1-year Treasury rate, dividend yield, and all Route 1 features. Failures retain the most recent usable data with an explicit warning. Cached mode genuinely selects <b>data/modeling/week5_model_dataset.csv</b>."), Spacer(1, 0.08 * inch)]
    architecture = Table([
        [P("DATA", "TableHead"), P("MODEL", "TableHead"), P("PRICE", "TableHead"), P("INTERFACE", "TableHead")],
        [P("Latest complete row<br/>or cached fallback", "TableCell"), P("Week 6 Route 1<br/>Random Forest", "TableCell"), P("Same-date market inputs<br/>+ BSM chooser", "TableCell"), P("Daily valuation date<br/>and status panel", "TableCell")],
    ], colWidths=[1.62 * inch] * 4)
    architecture.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#C7D3E0")), ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BLUE), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [architecture, Spacer(1, 0.2 * inch), P("5. PDF requirement and deliverable locations", "H1x"), delivery_table(), PageBreak()]

    story += [P("6. Verification and limitations", "H1x"), P("Verification", "H2x"), bullet("Automated tests cover event rules, purge windows, summaries, daily date cutoffs, one-attempt refresh gating, cached-source selection, and same-row market inputs."), bullet("The analysis regenerates detail, summary, JSON, and plots from the saved modeling dataset."), bullet("The Streamlit application is smoke-tested against the latest valuation workflow and worst-case files."), P("Limitations", "H2x"), bullet("The 2022 rate observations form a long, serially correlated regime."), bullet("Monthly refits deliberately do not consume labels released partway through the same month."), bullet("Monte Carlo labels are numerical references rather than observed market transactions."), bullet("Daily inputs are latest-completed observations, not intraday quotes; upstream publication delays can make the valuation date earlier than the target date."), bullet("The app remains a research prototype, not a trading or production quote system."), Spacer(1, 0.12 * inch), P("Reproduction", "H2x"), P("<font name='Courier'>python scripts\\analyze_week7.py</font><br/><font name='Courier'>python -m unittest discover -s tests -v</font><br/><font name='Courier'>python -m streamlit run app.py</font>"), Spacer(1, 0.28 * inch), P("Conclusion", "H1x"), P("Week 7 now combines controlled sensitivity, genuine historical worst-case evaluation, and a daily latest-completed-data pricing prototype with safe cached fallback. The worst-case evidence shows that abrupt volatility spikes remain the selected model's main weakness."), Spacer(1, 0.25 * inch), P("Prepared from the repository's verified Week 7 outputs and documentation.", "Smallx")]

    doc.build(story)
    return OUTPUT


if __name__ == "__main__":
    print(build())
