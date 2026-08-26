"""Build the polished Week 7 weekly report PDF."""

from __future__ import annotations

from pathlib import Path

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
        ["50% volatility spike + 200 bp rate hike", "Complete", "week 7 results/stress_test.csv\nweek 7 results/plots/joint_stress_test.png"],
        ["Comprehensive sensitivity report", "Complete", "docs/week7_sensitivity_and_stress_report.md"],
        ["Pricing tool prototype", "Complete", "app.py\nscripts/week7_app_support.py"],
        ["Basic UI and functionality", "Complete", "Route 1 quote, editable paper defaults, market snapshot, sensitivity and stress panels"],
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
    doc = BaseDocTemplate(str(OUTPUT), pagesize=letter, leftMargin=0.68 * inch, rightMargin=0.68 * inch, topMargin=0.66 * inch, bottomMargin=0.62 * inch, title="Week 7 Weekly Report", author="Chooser Option Pricing Project")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, leftPadding=0, rightPadding=0, topPadding=0.08 * inch, bottomPadding=0.05 * inch)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPageEnd=header_footer)])

    story = [Spacer(1, 0.22 * inch), P("WEEK 7 | WEEKLY REPORT", "Subtitle"), P("Advanced Analysis, Streamlit Tool,<br/>and Real-Data Integration", "ReportTitle"), P("Advanced Chooser Option Pricing Model with Real-World Data & Machine Learning<br/><b>Reporting date:</b> August 26, 2026", "Subtitle")]
    status = Table([[P("STATUS", "TableHead"), P("COMPLETE", "TableHead")]], colWidths=[1.0 * inch, 1.1 * inch], rowHeights=[0.33 * inch])
    status.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), NAVY), ("BACKGROUND", (1, 0), (1, 0), GREEN), ("BOX", (0, 0), (-1, -1), 0.5, colors.white), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [status, Spacer(1, 0.25 * inch), P("Executive summary", "H1x"), P("Week 7 completes the project plan's advanced-analysis and tool-development module. The final Week 6 Route 1 pipeline is reused without retraining: a Random Forest forecasts future 20-day realized volatility, and the forecast enters the BSM simple-chooser formula. The work measures price sensitivity to controlled input shocks, implements the prescribed joint extreme scenario, provides a Streamlit research interface, and integrates cached and optional live market data."), Spacer(1, 0.08 * inch)]
    metrics = Table([[metric_card("$21.5346", "Baseline chooser price"), metric_card("20.7476%", "Baseline predicted volatility"), metric_card("$25.9956", "Joint-stress price"), metric_card("+20.72%", "Joint-stress price change")]], colWidths=[1.62 * inch] * 4)
    metrics.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    story += [metrics, Spacer(1, 0.2 * inch), P("Scope and interpretation", "H2x"), bullet("All scenario prices use the final Week 6 Route 1 model and the BSM simple-chooser formula."), bullet("The paper contract is the sensitivity baseline: S=156.7, K=150, r=0.15%, q=2.33%, T1=0.5 years, and T2=1.0 year."), bullet("Sensitivity and stress results measure fitted-pipeline price response, not MAE, RMSE, R2, causal effects, or realized trading profit."), bullet("The dashboard defaults to cached historical real-market data and can optionally invoke the established API pipeline."), PageBreak()]

    story += [Spacer(1, 0.28 * inch), P("1. Work completed", "H1x")]
    completed = [
        "Reused the final Week 6 Route 1 Random Forest without retraining or reopening the sealed test evaluation.",
        "Built a development-only median feature baseline and tested all 24 Route 1 inputs one at a time at P10, P25, P50, P75, and P90.",
        "Recorded both predicted-volatility and final chooser-price changes for every controlled input scenario.",
        "Applied a joint 50% volatility-input spike and 200 bp rate hike in one scenario.",
        "Produced detailed CSVs, rankings, charts, JSON summaries, methodology documentation, and automated tests.",
        "Built a Streamlit prototype with editable paper-contract defaults, Route 1 pricing, a current feature snapshot, sensitivity ranking, and stress panels.",
        "Integrated the existing download and preprocessing pipeline behind a single refresh command and UI control.",
        "Added cached-data mode, API preflight checks, atomic status updates, timestamps, latest-data reporting, and captured log summaries.",
    ]
    story += [bullet(item) for item in completed]
    story += [Spacer(1, 0.1 * inch), P("2. Main findings", "H1x"), P("The median-feature baseline produces a Route 1 volatility forecast of <b>20.7476%</b> and a chooser price of <b>21.5346 USD</b>. The joint stress raises the forecast to <b>25.0156%</b> and the price to <b>25.9956 USD</b>, an increase of <b>4.4610 USD (20.72%)</b>."), P("Across the one-at-a-time P10-P90 tests, the largest maximum absolute price changes came from <b>treasury_1y</b>, <b>vix_close</b>, <b>treasury_10y</b>, <b>dividend_yield_ttm</b>, and <b>treasury_3m</b>. These rankings describe how the trained model responds inside controlled scenarios; they do not establish economic causality."), Spacer(1, 0.12 * inch)]
    ranking = PLOTS / "sensitivity_ranking.png"
    if ranking.exists():
        story += [Image(str(ranking), width=5.1 * inch, height=3.57 * inch), Spacer(1, 0.04 * inch), P("Figure 1. Route 1 one-at-a-time sensitivity ranking over development-set P10-P90 inputs.", "Smallx")]
    story += [PageBreak(), P("3. Joint extreme scenario", "H1x"), P("The stress test implements the two shocks specified in the project plan at the same time. Realized-volatility features and VIX are multiplied by 1.50. The 3M, 1Y, and 10Y Treasury inputs rise by 200 bp, and the BSM risk-free rate also rises by 200 bp. Spot, strike, dividend yield, choice time, maturity, and all remaining inputs stay fixed."), Spacer(1, 0.08 * inch)]
    stress_data = [
        [P("Scenario", "TableHead"), P("Predicted vol.", "TableHead"), P("Option price", "TableHead"), P("Change", "TableHead")],
        [P("Paper-parameter baseline", "TableCell"), P("20.7476%", "TableCell"), P("21.5346 USD", "TableCell"), P("0.00%", "TableCell")],
        [P("Joint volatility spike and rate hike", "TableCell"), P("25.0156%", "TableCell"), P("25.9956 USD", "TableCell"), P("+20.72%", "TableCell")],
    ]
    stress_table = Table(stress_data, colWidths=[2.65 * inch, 1.2 * inch, 1.25 * inch, 1.0 * inch])
    stress_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D3E0")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [stress_table, Spacer(1, 0.18 * inch)]
    stress_image = PLOTS / "joint_stress_test.png"
    if stress_image.exists():
        story += [Image(str(stress_image), width=6.25 * inch, height=3.91 * inch), P("Figure 2. Fixed-paper-contract Route 1 price before and after the joint stress.", "Smallx")]
    story += [Spacer(1, 0.16 * inch), P("Interpretation", "H2x"), P("The price increase contains two linked channels: stressed market features increase the Random Forest volatility forecast, while the higher BSM rate changes discounting and the chooser boundary. The combined number should therefore be read as a full-pipeline scenario result, not a standalone vega or rho calculation."), PageBreak()]

    story += [P("4. Tool and data integration", "H1x"), P("The Streamlit prototype is available through <b>app.py</b>. It displays the Route 1 chooser quote, predicted volatility, feature date and source, market snapshot, sensitivity ranking, joint-stress comparison, and refresh status. Contract inputs default to the paper values and are user-editable with basic validation."), P("Cached mode is the operational default. The app uses <b>data/modeling/week5_model_dataset.csv</b> and records zero network requests. The current cached feature date is <b>2024-12-02</b>. Optional live refresh executes the established raw-data pull and preprocessing scripts; it validates API configuration first and writes an atomic machine-readable status file."), Spacer(1, 0.08 * inch)]
    architecture = Table([
        [P("DATA", "TableHead"), P("MODEL", "TableHead"), P("PRICE", "TableHead"), P("INTERFACE", "TableHead")],
        [P("Cached real-market features<br/>or optional API refresh", "TableCell"), P("Week 6 Route 1<br/>Random Forest", "TableCell"), P("Predicted volatility<br/>+ BSM chooser", "TableCell"), P("Streamlit dashboard<br/>and status panel", "TableCell")],
    ], colWidths=[1.62 * inch] * 4)
    architecture.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#C7D3E0")), ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BLUE), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [architecture, Spacer(1, 0.2 * inch), P("5. PDF requirement and deliverable locations", "H1x"), delivery_table(), PageBreak()]

    story += [P("6. Verification and limitations", "H1x"), P("Verification", "H2x"), bullet("All 52 repository tests passed, including 8 Week 7 tests."), bullet("Streamlit's local application test completed with zero exceptions."), bullet("A live server smoke test returned HTTP 200 from the Streamlit health endpoint."), bullet("Cached mode reports status cached_ready, data date 2024-12-02, and zero network requests."), P("Limitations", "H2x"), bullet("One-at-a-time shocks intentionally break observed feature correlations."), bullet("Random Forest response curves are stepwise and cannot extrapolate smoothly beyond training support."), bullet("The app is an on-demand research tool, not an intraday streaming feed, production quote service, or trading system."), bullet("The final Route 1 model is scored on refreshed features but is not automatically retrained."), bullet("Free API limits can restrict historical news coverage; cached mode remains available without network access."), Spacer(1, 0.12 * inch), P("Reproduction", "H2x"), P("<font name='Courier'>.\\.venv\\Scripts\\python.exe scripts\\analyze_week7.py</font><br/><font name='Courier'>.\\.venv\\Scripts\\python.exe scripts\\refresh_week7_data.py --use-cached</font><br/><font name='Courier'>.\\.venv\\Scripts\\python.exe -m streamlit run app.py</font><br/><font name='Courier'>.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v</font>"), Spacer(1, 0.28 * inch), P("Conclusion", "H1x"), P("Week 7 is complete. The project now combines controlled model-price sensitivity, a transparent joint stress, an interactive Route 1 pricing prototype, and a resilient cached/optional-live data workflow. These deliverables establish the foundation for Week 8's final reporting, demonstration, and presentation work."), Spacer(1, 0.25 * inch), P("Prepared from the repository's verified Week 7 outputs and documentation.", "Smallx")]

    doc.build(story)
    return OUTPUT


if __name__ == "__main__":
    print(build())
