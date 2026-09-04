"""Build the 13-page Week 8 final research report PDF."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "week8_final_report.pdf"
VISUALS = ROOT / "output" / "visual"
WEEK6 = ROOT / "week 6 results"
WEEK7 = ROOT / "week 7 results"
WEEK8 = ROOT / "week 8 results"
APP_SHOT = VISUALS / "week8_dashboard.png"

NAVY = colors.HexColor("#112F4A")
BLUE = colors.HexColor("#2A78A6")
CYAN = colors.HexColor("#55B3D9")
PALE = colors.HexColor("#EDF5F9")
GOLD = colors.HexColor("#D89A2B")
RED = colors.HexColor("#B23A48")
GREEN = colors.HexColor("#2C7A64")
INK = colors.HexColor("#1F2933")
GRAY = colors.HexColor("#647482")
LIGHT = colors.HexColor("#D5E1E8")
PAGE_W, PAGE_H = letter
LEFT, RIGHT = 0.72 * inch, PAGE_W - 0.72 * inch


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def wrap_text(text: str, font_name: str, font_size: float, width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if stringWidth(candidate, font_name, font_size) <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        lines.append(current)
    return lines


class Report:
    def __init__(self, output: Path):
        output.parent.mkdir(parents=True, exist_ok=True)
        self.c = canvas.Canvas(str(output), pagesize=letter)
        self.c.setTitle("Week 8 Final Report - Advanced Chooser Option Pricing")
        self.c.setAuthor("Chooser Option Pricing Project")
        self.page = 0
        self.y = PAGE_H - 0.85 * inch

    def new_page(self, title: str, kicker: str = "WEEK 8 FINAL REPORT"):
        if self.page:
            self._footer()
            self.c.showPage()
        self.page += 1
        self.c.setFillColor(NAVY)
        self.c.rect(0, PAGE_H - 0.18 * inch, PAGE_W, 0.18 * inch, fill=1, stroke=0)
        self.c.setFont("Helvetica-Bold", 7.6)
        self.c.setFillColor(BLUE)
        self.c.drawString(LEFT, PAGE_H - 0.48 * inch, kicker)
        self.c.setFont("Helvetica-Bold", 21)
        self.c.setFillColor(NAVY)
        self.c.drawString(LEFT, PAGE_H - 0.82 * inch, title)
        self.c.setStrokeColor(LIGHT)
        self.c.line(LEFT, PAGE_H - 0.95 * inch, RIGHT, PAGE_H - 0.95 * inch)
        self.y = PAGE_H - 1.19 * inch

    def _footer(self):
        self.c.setStrokeColor(LIGHT)
        self.c.line(LEFT, 0.48 * inch, RIGHT, 0.48 * inch)
        self.c.setFillColor(GRAY)
        self.c.setFont("Helvetica", 7.2)
        self.c.drawString(LEFT, 0.30 * inch, "Advanced Chooser Option Pricing | Research use only")
        self.c.drawRightString(RIGHT, 0.30 * inch, f"Page {self.page}")

    def heading(self, text: str, color=BLUE, size: float = 12):
        self.y -= 2
        self.c.setFont("Helvetica-Bold", size)
        self.c.setFillColor(color)
        self.c.drawString(LEFT, self.y, text)
        self.y -= size + 7

    def para(self, text: str, size: float = 9.2, leading: float = 13.2, color=INK, bold: bool = False):
        name = "Helvetica-Bold" if bold else "Helvetica"
        self.c.setFont(name, size)
        self.c.setFillColor(color)
        for line in wrap_text(text, name, size, RIGHT - LEFT):
            self.c.drawString(LEFT, self.y, line)
            self.y -= leading
        self.y -= 4

    def bullets(self, items: list[str], size: float = 8.9, leading: float = 12.5):
        for item in items:
            lines = wrap_text(item, "Helvetica", size, RIGHT - LEFT - 22)
            self.c.setFillColor(BLUE)
            self.c.circle(LEFT + 4, self.y + 3, 2.1, fill=1, stroke=0)
            self.c.setFillColor(INK)
            self.c.setFont("Helvetica", size)
            for line in lines:
                self.c.drawString(LEFT + 16, self.y, line)
                self.y -= leading
            self.y -= 3

    def callout(self, title: str, text: str, color=BLUE, height: float = 0.82 * inch):
        y0 = self.y - height
        self.c.setFillColor(PALE)
        self.c.roundRect(LEFT, y0, RIGHT - LEFT, height, 7, fill=1, stroke=0)
        self.c.setFillColor(color)
        self.c.rect(LEFT, y0, 5, height, fill=1, stroke=0)
        self.c.setFont("Helvetica-Bold", 9.5)
        self.c.drawString(LEFT + 17, self.y - 19, title)
        self.c.setFont("Helvetica", 8.5)
        self.c.setFillColor(INK)
        yy = self.y - 35
        for line in wrap_text(text, "Helvetica", 8.5, RIGHT - LEFT - 36)[:4]:
            self.c.drawString(LEFT + 17, yy, line)
            yy -= 11
        self.y = y0 - 10

    def metrics(self, values: list[tuple[str, str, colors.Color]]):
        gap = 8
        width = (RIGHT - LEFT - gap * (len(values) - 1)) / len(values)
        height = 0.73 * inch
        for index, (value, label, color) in enumerate(values):
            x = LEFT + index * (width + gap)
            self.c.setFillColor(PALE)
            self.c.setStrokeColor(LIGHT)
            self.c.roundRect(x, self.y - height, width, height, 6, fill=1, stroke=1)
            self.c.setFillColor(color)
            value_size = 17 if len(value) <= 10 else (13 if len(value) <= 16 else 10)
            self.c.setFont("Helvetica-Bold", value_size)
            self.c.drawCentredString(x + width / 2, self.y - 24, value)
            self.c.setFillColor(GRAY)
            self.c.setFont("Helvetica", 7.4)
            for j, line in enumerate(wrap_text(label, "Helvetica", 7.4, width - 12)[:2]):
                self.c.drawCentredString(x + width / 2, self.y - 40 - j * 9, line)
        self.y -= height + 13

    def table(self, rows: list[list[str]], widths: list[float], font_size: float = 7.7):
        style = ParagraphStyle("cell", fontName="Helvetica", fontSize=font_size, leading=font_size + 2, textColor=INK)
        head = ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=font_size, leading=font_size + 2, textColor=colors.white)
        data = [[Paragraph(str(cell), head if i == 0 else style) for cell in row] for i, row in enumerate(rows)]
        table = Table(data, colWidths=widths, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
            ("GRID", (0, 0), (-1, -1), 0.45, LIGHT),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        _, height = table.wrapOn(self.c, RIGHT - LEFT, self.y)
        table.drawOn(self.c, LEFT, self.y - height)
        self.y -= height + 12

    def image(self, path: Path, width: float, height: float, caption: str):
        if not path.exists():
            return
        x = LEFT + (RIGHT - LEFT - width) / 2
        self.c.drawImage(str(path), x, self.y - height, width=width, height=height, preserveAspectRatio=True, anchor="c")
        self.y -= height + 10
        self.c.setFont("Helvetica-Oblique", 7.4)
        self.c.setFillColor(GRAY)
        for line in wrap_text(caption, "Helvetica-Oblique", 7.4, RIGHT - LEFT):
            self.c.drawCentredString(PAGE_W / 2, self.y, line)
            self.y -= 9
        self.y -= 3

    def close(self):
        self._footer()
        self.c.save()


def boosting_plot() -> Path:
    VISUALS.mkdir(parents=True, exist_ok=True)
    path = VISUALS / "week8_boosting_extrapolation.png"
    data = pd.read_csv(ROOT / "data" / "modeling" / "week5_model_dataset.csv")
    test = data.loc[data["split"] == "test"].reset_index(drop=True)
    pred = pd.read_csv(WEEK6 / "test_predictions.csv")
    development_max = data.loc[data["split"].isin(["train", "validation"]), "raw_close"].max()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.scatter(test["raw_close"], pred["actual_mc_price"], s=18, alpha=0.72, label="MC numerical label", color="#17365D")
    ax.scatter(test["raw_close"], pred["route2_gbr_price"], s=18, alpha=0.78, label="Direct GBDT", color="#D04A4A")
    ax.axvline(development_max, color="#D89A2B", linestyle="--", linewidth=2, label=f"Development max spot: ${development_max:.2f}")
    ax.set_xlabel("JPM nominal spot (USD)")
    ax.set_ylabel("Chooser price (USD)")
    ax.set_title("Direct GBDT plateaus after the chronological price-level shift")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def build() -> Path:
    metrics = load(WEEK6 / "comparative_metrics.json")
    uncertainty = load(WEEK8 / "uncertainty_calibration.json")
    diagnosis = load(WEEK8 / "boosting_failure_diagnosis.json")
    support = load(WEEK8 / "model_support.json")
    week7 = load(WEEK7 / "week7_summary.json")
    boost_chart = boosting_plot()
    report = Report(OUTPUT)

    # 1 - Cover
    report.page = 1
    report.c.setFillColor(NAVY)
    report.c.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    report.c.setFillColor(CYAN)
    report.c.rect(0, PAGE_H - 0.25 * inch, PAGE_W, 0.25 * inch, fill=1, stroke=0)
    report.c.setFillColor(colors.white)
    report.c.setFont("Helvetica-Bold", 9)
    report.c.drawString(0.82 * inch, PAGE_H - 1.15 * inch, "QUANTITATIVE RESEARCH & TRADING | FINAL PROJECT REPORT")
    report.c.setFont("Helvetica-Bold", 31)
    y = PAGE_H - 2.15 * inch
    for line in ["Advanced Chooser Option", "Pricing Model with", "Real-World Data and", "Machine Learning"]:
        report.c.drawString(0.82 * inch, y, line)
        y -= 0.48 * inch
    report.c.setStrokeColor(CYAN)
    report.c.setLineWidth(4)
    report.c.line(0.82 * inch, y - 0.05 * inch, 4.6 * inch, y - 0.05 * inch)
    report.c.setFont("Helvetica", 13)
    report.c.setFillColor(colors.HexColor("#CBE3EF"))
    report.c.drawString(0.82 * inch, y - 0.55 * inch, "Week 8 tool finalization, evidence synthesis, and research roadmap")
    report.c.setFont("Helvetica-Bold", 12)
    report.c.setFillColor(colors.white)
    report.c.drawString(0.82 * inch, 1.25 * inch, "Reporting date: September 3, 2026")
    report.c.setFont("Helvetica", 9)
    report.c.setFillColor(colors.HexColor("#9FB7C7"))
    report.c.drawString(0.82 * inch, 0.85 * inch, "JPM | K = $150 | T1 = 0.5 years | T2 = 1.0 year")
    report.c.drawString(0.82 * inch, 0.62 * inch, "Research and education only - not a market quote or investment recommendation")

    # 2
    report.new_page("Executive summary")
    report.para("This project reproduces a simple European chooser option, creates a multi-source JPM daily feature pipeline, evaluates traditional and machine-learning pricing routes, and delivers a final dual-pricing dashboard with explicit model-risk controls.", size=10.2, leading=15)
    pm = metrics["price_metrics"]
    report.metrics([
        ("$2.23", "Hybrid RF + BSM test MAE", GREEN),
        ("16.9%", "MAE reduction vs current-vol BSM", GREEN),
        ("-$2.24", "Direct GBDT test R-squared", RED),
        ("253", "Sealed chronological test dates", BLUE),
    ])
    report.heading("Principal findings")
    report.bullets([
        "The selected hybrid predicts future 20-day realized volatility with a Random Forest and retains the BSM chooser pricing map.",
        "Hybrid test MAE is $2.2274 versus $2.6803 for current-volatility BSM; RMSE falls from $3.8104 to $3.3224.",
        "Direct Gradient Boosting fails under a chronological price-level range shift: test MAE is $33.3117 and predictions plateau.",
        "Historical stress testing shows a split result: the hybrid improves during rate spikes but underperforms during abrupt volatility spikes.",
        "Week 8 converts the prototype into a research tool with dual quotes, empirical residual bands, model-age disclosure, and train-plus-validation OOD checks.",
    ])
    report.callout("Critical interpretation", "The supervised price target is an optimal-boundary Monte Carlo numerical label generated inside the project. It is not an observed chooser-option transaction price.", RED)
    report.heading("Final deliverables")
    report.para("A deployable Streamlit research dashboard, this 13-page PDF report, a reproducible Week 8 artifact builder, automated tests, and a 5-10 minute captioned 1080p tool demonstration. A presentation deck was explicitly excluded.")

    # 3
    report.new_page("Instrument and end-to-end architecture")
    report.heading("Simple European chooser")
    report.para("At choice time T1, the holder selects whether the contract becomes a European call or put with common strike K and final maturity T2. The fixed research contract uses K = $150, T1 = 0.5 years, and T2 = 1.0 year.")
    report.callout("Optimal choice boundary", "Choose the call when S(T1) >= K exp(-(r-q)(T2-T1)); otherwise choose the put. The boundary reflects carry and differs from the paper's simplified S(T1) >= K rule.")
    report.heading("Research system")
    report.table([
        ["Layer", "Inputs", "Output and control"],
        ["Collection", "JPM prices/dividends/news; Treasury; VIX", "Timestamped raw datasets and coverage logs"],
        ["Feature pipeline", "Nominal and adjusted prices; macro and sentiment", "24 valuation-date features; past-only alignment"],
        ["Traditional models", "Spot, rate, dividend, volatility, contract", "Closed form and Monte Carlo numerical references"],
        ["ML Route 1", "24 features -> future realized volatility", "Random Forest forecast -> BSM chooser price"],
        ["ML Route 2", "Spot + 24 features -> MC price", "Direct Gradient Boosting research comparator"],
        ["Week 7-8", "Saved results and latest complete row", "Stress tests, dual quotes, errors, OOD, refresh status"],
    ], [1.15 * inch, 2.65 * inch, 2.75 * inch], 7.6)
    report.heading("Design principle")
    report.para("Machine learning is most useful here as a state estimator inside a financial pricing architecture. Keeping the pricing map explicit preserves spot scaling, discounting, positivity, and interpretable sensitivities while still allowing a data-driven volatility forecast.")

    # 4
    report.new_page("Data, features, and leakage controls")
    report.metrics([
        ("24", "Valuation-date ML features", BLUE),
        ("1,156", "Training observations", NAVY),
        ("232", "Validation observations", NAVY),
        ("20d", "Purge and forecast horizon", GOLD),
    ])
    report.heading("Feature groups")
    report.table([
        ["Group", "Examples", "Purpose"],
        ["Return and momentum", "Daily/log returns; 5d/20d momentum", "Direction and recent path"],
        ["Volume and volatility", "Volume z-score; 5d/20d/60d realized vol", "Activity and volatility state"],
        ["Market volatility", "VIX; VIX change; JPM-VIX correlations", "Forward-looking market regime proxy"],
        ["Rates", "3m/1y/10y Treasury; term spread; momentum", "Discounting and macro regime"],
        ["Corporate and text", "TTM dividend/yield; sentiment; news count", "Carry and timestamped event context"],
    ], [1.42 * inch, 2.7 * inch, 2.43 * inch], 7.6)
    report.heading("Leakage policy")
    report.bullets([
        "Nominal close represents pricing state; adjusted close is used for return and volatility features.",
        "Treasury and VIX observations are forward-filled only from the past, with a five-trading-day limit.",
        "News after 16:00 New York time and weekend releases map to the next trading day.",
        "Future volatility uses returns t+1 through t+20; current-date return is excluded from the target.",
        "The chronological 70/15/15 split uses 20-day purge gaps; Week 6 cross-validation also uses a 20-day gap.",
        "Preprocessing is fitted within each scikit-learn pipeline rather than on the full dataset.",
    ])
    report.callout("Coverage caveat", "Free-tier sentiment history is incomplete. The binary availability feature distinguishes missing historical coverage from a covered day with no JPM news.", GOLD)

    # 5
    report.new_page("BSM and Monte Carlo validation")
    report.heading("Implemented pricing engines")
    report.bullets([
        "European BSM call and put prices with continuous dividend yield.",
        "Simple chooser closed form used as the deterministic pricing engine.",
        "Paper-rule risk-neutral GBM Monte Carlo for reproduction.",
        "Optimal-boundary Monte Carlo with antithetic sampling and common random numbers for stable numerical labels.",
    ])
    report.heading("Paper parameter anchor")
    report.metrics([
        ("$29.2265", "Paper-rule MC price", NAVY),
        ("$0.0435", "Monte Carlo standard error", BLUE),
        ("500,000", "Simulation paths", GREEN),
        ("52.53%", "Call choice fraction", GOLD),
    ])
    report.heading("Week 4 numerical benchmark")
    report.table([
        ["Metric", "Result", "Interpretation"],
        ["Dates", "101", "Periodic JPM valuation states"],
        ["MAE", "$0.044873", "Paper choice rule vs optimal boundary"],
        ["RMSE", "$0.062522", "Numerical specification difference"],
        ["R-squared", "0.999998", "Same risk-neutral GBM state variables"],
        ["Mean reference MC SE", "$0.034606", "Simulation uncertainty of reference"],
    ], [1.45 * inch, 1.25 * inch, 3.85 * inch])
    report.callout("Do not overstate this benchmark", "These errors do not measure accuracy against actual CME or chooser-option transactions. Both sides are numerical outputs under related risk-neutral GBM assumptions.", RED)

    # 6
    report.new_page("Week 5-6 machine-learning architecture")
    report.heading("Route 1 - volatility forecast plus BSM", GREEN)
    report.para("A Random Forest predicts log future 20-day realized volatility from the 24 feature vector. The prediction is exponentiated, clipped to a positive range, and passed to the chooser closed form. This route preserves the financial price response to spot, rate, dividend yield, strike, and time.")
    report.heading("Route 2 - direct Gradient Boosting", RED)
    report.para("A GradientBoostingRegressor consumes nominal spot plus the 24 features and predicts log(MC price / 150). This is an end-to-end research comparator: it must learn the price map, state dependence, and extrapolation behavior from a single-underlying chronological sample.")
    report.heading("Selection and sealed evaluation")
    report.table([
        ["Stage", "Dates / observations", "Use"],
        ["Train", "1,156 through 2022-10-28", "Five-fold time-series search with 20-day gap"],
        ["Purge", "20 trading days", "Prevents target overlap"],
        ["Validation", "232 through 2023-10-31", "Development and final refit"],
        ["Purge", "20 trading days", "Separates development from test"],
        ["Sealed test", "253; 2023-11-30 to 2024-12-02", "One-time out-of-sample comparison"],
    ], [1.15 * inch, 2.2 * inch, 3.2 * inch], 7.6)
    report.callout("Oracle is diagnostic only", "The future-volatility BSM oracle uses realized volatility that is unknown at valuation time. It measures the potential value of a better volatility estimate and cannot be deployed.", GOLD)

    # 7
    report.new_page("Comparative out-of-sample performance")
    report.table([
        ["Model", "MAE", "RMSE", "R-squared", "Decision"],
        ["Current-volatility BSM", "2.6803", "3.8104", "0.9681", "Deployable benchmark"],
        ["RF volatility + BSM", "2.2274", "3.3224", "0.9758", "Selected hybrid route"],
        ["Direct Gradient Boosting", "33.3117", "38.4176", "-2.2386", "Reject in current form"],
        ["Future-vol BSM oracle", "0.0843", "0.1108", "1.0000", "Diagnostic only"],
    ], [2.15 * inch, 0.8 * inch, 0.8 * inch, 0.85 * inch, 1.95 * inch], 7.4)
    report.image(WEEK6 / "plots" / "test_price_comparison.png", 6.5 * inch, 3.25 * inch, "Figure 1. Week 6 sealed-test price paths. The direct GBDT line loses the rising price level, while both structure-preserving routes follow it.")
    report.heading("Decision")
    report.para("The hybrid reduces MAE by 16.9% and RMSE by 12.8% versus current-volatility BSM. In the 20 test observations above the training realized-volatility 80th percentile, hybrid MAE is $0.1625 versus $6.1153 for the benchmark; however, later historical stress tests show that this result does not generalize to every abrupt volatility transition.")

    # 8
    report.new_page("Why direct Gradient Boosting failed")
    report.image(boost_chart, 6.55 * inch, 3.32 * inch, "Figure 2. The GBDT prediction range compresses after the test-period spot moves beyond development support.")
    report.metrics([
        (f"${diagnosis['development_spot_maximum']:.2f}", "Development maximum spot", GOLD),
        (f"${diagnosis['test_spot_maximum']:.2f}", "Test maximum spot", RED),
        (f"{diagnosis['label_spot_correlation']:.3f}", "Test label-spot correlation", NAVY),
        ("$18.83-26.38", "Direct GBDT prediction range", RED),
    ])
    report.heading("Primary mechanism")
    report.para("Ordinary regression trees partition the observed feature space and return averages within terminal leaves. They do not extend a learned linear price slope beyond the training range. The fixed $150 strike makes nominal spot the dominant level variable: the MC test label spans $15.10-$102.20, while GBDT predictions plateau in a narrow band.")
    report.heading("Secondary contributors")
    report.bullets([
        "Only one underlying and one fixed contract limit cross-sectional moneyness and maturity variation.",
        "A small non-stationary daily sample encourages regime-specific splits rather than invariant pricing relationships.",
        "The direct model discards known homogeneity, monotonicity, discounting, and boundary structure.",
        "The target is itself generated by a pricing model, so an unconstrained surrogate is solving a harder problem than necessary.",
    ], 8.4, 11.6)
    report.callout("Scope of the conclusion", "This is a failure of the direct GBDT specification under this chronological split. It is not evidence that all boosting algorithms or all hybrid boosting applications fail.", RED, 0.70 * inch)

    # 9
    report.new_page("Sensitivity and genuine historical stress")
    report.image(WEEK7 / "plots" / "worst_case_performance.png", 6.35 * inch, 3.25 * inch, "Figure 3. Monthly expanding-window Route 1 and current-volatility BSM performance on genuine stress dates.")
    overall, vol, rate = week7["worst_case_performance"]
    report.table([
        ["Historical group", "Dates", "Hybrid MAE", "BSM MAE", "Hybrid improvement"],
        ["All worst-case dates", str(overall["observations"]), f"{overall['route1_price_mae']:.4f}", f"{overall['baseline_price_mae']:.4f}", f"{overall['route1_price_mae_improvement_pct']:+.2f}%"],
        ["Volatility spikes", str(vol["observations"]), f"{vol['route1_price_mae']:.4f}", f"{vol['baseline_price_mae']:.4f}", f"{vol['route1_price_mae_improvement_pct']:+.2f}%"],
        ["Rate spikes", str(rate["observations"]), f"{rate['route1_price_mae']:.4f}", f"{rate['baseline_price_mae']:.4f}", f"{rate['route1_price_mae_improvement_pct']:+.2f}%"],
    ], [2.1 * inch, 0.65 * inch, 1.15 * inch, 1.15 * inch, 1.5 * inch], 7.5)
    report.heading("Interpretation")
    report.para("The hybrid improves during the gradual 2022 rate regime but reacts too slowly to abrupt volatility transitions, including COVID-era shocks. This is the main worst-case weakness and a strong reason to add implied-volatility term structure, jump-sensitive intraday measures, regime gating, and OOD fallback logic.")

    # 10
    report.new_page("Week 8 final tool and safeguards")
    report.image(APP_SHOT, 6.55 * inch, 3.68 * inch, "Figure 4. Final Streamlit dashboard on the latest complete 2026-09-02 row. The OOD warning is active because three monitored inputs exceed development support.")
    report.metrics([
        (f"+/-${uncertainty['baseline_bsm_margin_usd']:.2f}", "BSM historical error margin", NAVY),
        (f"+/-${uncertainty['hybrid_ml_bsm_margin_usd']:.2f}", "Hybrid historical error margin", GREEN),
        (support["model_training_cutoff"], "Model training cutoff", GOLD),
        (support["scope"], "OOD reference sample", BLUE),
    ])
    report.heading("Operational behavior")
    report.bullets([
        "Dual prices share the contract and valuation-date market inputs; only the volatility input differs.",
        "The error band is the conservative observed 90th percentile of absolute Week 6 test residuals. It is not a confidence interval and has no prospective coverage guarantee.",
        "Spot plus all 24 features are checked against train-plus-validation min/max support. Breaches preserve both prices but favor the BSM benchmark.",
        "The dashboard exposes data date, source, refresh status, performance trends, sensitivity, and stress evidence.",
        "Daily refresh attempts once per target market date; a failure retains the most recent usable dataset and records the error.",
    ], 8.1, 10.8)

    # 11
    report.new_page("Additional data research and priorities")
    report.table([
        ["Priority", "Data", "Value", "Availability / constraint"],
        ["1", "JPM option bid/ask, trades, IV, Greeks, strike, expiry, volume, OI", "Build an arbitrage-filtered IV surface; liquidity-aware labels; observable validation", "Cboe DataShop / OPRA-derived products; generally paid and licensed"],
        ["2", "VIX9D, VIX, VIX3M, VVIX, SKEW; full rates curve; credit spreads", "Forward-looking volatility term structure and cross-asset regime", "Index histories vary by source and license; methodology must be consistent"],
        ["3", "Intraday returns, realized kernels, jumps, order flow, spreads", "Faster shock detection and execution/liquidity state", "Large licensed datasets; careful timestamp synchronization"],
        ["3", "Earnings dates/surprises, analyst dispersion, news embeddings", "Event risk and semantic state beyond a scalar sentiment score", "Point-in-time vendor fields needed to avoid revision leakage"],
    ], [0.55 * inch, 2.0 * inch, 2.15 * inch, 1.85 * inch], 6.8)
    report.heading("Why the option surface comes first")
    report.para("Chooser value depends on future optionality and therefore on the market's forward-looking distribution, not only trailing realized volatility. A JPM vanilla surface adds skew, term structure, liquidity, and event premia while also providing observable instruments for calibration. Cboe Option Trades and Option Intervals document trade, NBBO, implied-volatility, Greek, volume, and open-interest fields, subject to product licensing.")
    report.heading("Data governance")
    report.bullets([
        "Store bid, ask, timestamps, exchange calendar, corporate actions, and vendor revision metadata.",
        "Filter crossed/stale quotes, prices below intrinsic value, zero bids, and static-arbitrage violations before surface construction.",
        "Separate free, paid/licensed, and unavailable sources in every experiment manifest.",
        "Never describe proposed fields as data already collected by this repository.",
    ])

    # 12
    report.new_page("ML integration roadmap")
    report.table([
        ["Stage", "Hybrid design", "Financial control", "Required validation"],
        ["1", "Forecast volatility or IV-surface factors -> BSM/Heston/local-vol/MC", "Explicit risk-neutral price map and Greeks", "Rolling origin; surface and hedge errors"],
        ["2", "Residual model on normalized moneyness, maturity, baseline price, Greeks", "Monotonicity, convexity, boundaries, calendar constraints", "Static-arbitrage audit; strike/maturity holdout"],
        ["3", "Regime classifier gates BSM, stochastic-vol, and residual correction", "Deterministic OOD fallback and model-age limit", "Stress transitions; calibration and coverage"],
        ["4", "Neural surrogate for Heston or rough-vol simulation/calibration", "Train on broad synthetic parameter support", "Surrogate vs numerical engine and Greeks"],
        ["5", "LSTM/TCN/Transformer dynamics for surface factors", "Arbitrage-free surface reconstruction", "Long panel; purge gaps; prospective test"],
    ], [0.55 * inch, 2.15 * inch, 2.0 * inch, 1.85 * inch], 6.8)
    report.heading("Recommended next experiment")
    report.para("Acquire a point-in-time JPM option panel, construct an arbitrage-clean implied-volatility surface, and compare Heston or local-vol calibration with a constrained residual correction. Retain a simple BSM benchmark, use moneyness rather than raw spot as a core coordinate, and hold out both future dates and strike-maturity regions.")
    report.heading("Acceptance metrics")
    report.bullets([
        "Price MAE/RMSE and implied-volatility error normalized by bid-ask spread.",
        "Delta-hedging P&L with transaction costs and discrete rebalancing.",
        "Static-arbitrage violations, monotonicity and convexity checks, and Greek stability.",
        "Interval coverage and width by volatility, liquidity, moneyness, and event regime.",
        "Latency, calibration stability, missing-data behavior, and deterministic fallback rate.",
    ])

    # 13
    report.new_page("Conclusions, limitations, and references")
    report.heading("Conclusion")
    report.para("The central result is architectural: machine learning adds value when it estimates a difficult state variable while the financial pricing map remains explicit. The selected RF volatility + BSM route improves the sealed-test average, while direct GBDT fails because the chronological test regime leaves its price support and regression-tree predictions cannot extrapolate the dominant level effect.")
    report.para("Week 8 makes the evidence usable through dual pricing, historical residual bands, model-age disclosure, OOD checks, performance trends, stress results, and safe data fallback. These controls do not convert the project into a production quote service; they make its research limitations visible.")
    report.heading("Material limitations")
    report.para("No observed chooser transaction labels; no full JPM implied-volatility surface; daily rather than intraday state; one underlying and fixed contract; BSM/GBM without stochastic volatility, jumps, costs, or discrete hedging; descriptive rather than prospectively calibrated error bands.", size=8.4, leading=11.5)
    report.heading("Selected references")
    references = [
        "Huang, Wang & Wan (2021), Exploration of JPMorgan Chooser Option Pricing.",
        "Rubinstein (1991), Chooser Options.",
        "Hull & White (1987), The Pricing of Options on Assets with Stochastic Volatilities.",
        "Bakshi, Cao & Chen (1997), Empirical Performance of Alternative Option Pricing Models.",
        "Gu, Kelly & Xiu (2020), Empirical Asset Pricing via Machine Learning.",
        "Cboe DataShop, Option Trades: datashop.cboe.com/option-trades.",
        "Cboe DataShop, Option Intervals: datashop.cboe.com/data-product-replacement/option-intervals.",
        "Cboe Global Indices, Selected SPX Target Expected Volatility Term Indices methodology.",
        "Ackerer, Tagasovska & Vatter (2020), Deep Smoothing of the Implied Volatility Surface, arXiv:1906.05065.",
        "Bayer & Stemper (2019), Deep Calibration of Rough Stochastic Volatility Models, arXiv:1810.03399.",
    ]
    report.bullets(references, 7.5, 10.0)
    report.callout("Reproducibility", "All quoted project metrics trace to saved CSV/JSON outputs. The report source is docs/week8_final_report.md and the deterministic builder is scripts/build_week8_report_pdf.py.", GREEN, 0.66 * inch)
    report.close()
    return OUTPUT


if __name__ == "__main__":
    print(build())
