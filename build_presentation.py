#!/usr/bin/env python3
"""Generate ForeCastVM_Presentation.pptx using ppt-visual design principles and verified data."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Corporate Blue + Modern Tech palette (from ppt-visual SKILL.md)
C_NAVY = RGBColor(0x1E, 0x3A, 0x5F)
C_DARK = RGBColor(0x0F, 0x17, 0x2A)
C_BLUE = RGBColor(0x02, 0x84, 0xC7)
C_EMERALD = RGBColor(0x05, 0x96, 0x69)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_BG = RGBColor(0xF5, 0xF7, 0xFA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_CODE_TEXT = RGBColor(0xE2, 0xE8, 0xF0)
C_SOFT_BLUE = RGBColor(0xE0, 0xF2, 0xFE)
C_SOFT_GREEN = RGBColor(0xDC, 0xFC, 0xE7)
C_SOFT_AMBER = RGBColor(0xFE, 0xF3, 0xC7)

CACHE_DIR = Path(".cache/slides")
DESKTOP_SHOT = Path(
    r"C:\Users\junai\.gemini\antigravity-cli\brain\88403b73-f51b-4f1d-8701-af668193cd94\.user_uploaded\uploaded_media_1796905548923.png"
)


def generate_input_chart(out_path: Path) -> Path:
    """Plot actual PlanetLab 20110303 input traces with Train/Val/Test split regions."""
    series: dict[int, list[tuple[int, float]]] = defaultdict(list)
    with Path("data/planetlab.csv").open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vm = int(row["vm_id"])
            if vm in (0, 6, 34, 38):
                series[vm].append((int(row["tick"]), float(row["cpu_fraction"]) * 100.0))

    fig, ax = plt.subplots(figsize=(6.2, 3.3), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.axvspan(0, 186, color="#E0F2FE", alpha=0.55, label="Train (0–186)")
    ax.axvspan(187, 235, color="#FEF3C7", alpha=0.55, label="Val (187–235)")
    ax.axvspan(236, 287, color="#DCFCE7", alpha=0.65, label="Test (236–287)")

    colors = {38: "#DC2626", 0: "#0284C7", 6: "#059669", 34: "#7C3AED"}
    for vm in (38, 0, 6):
        pts = sorted(series[vm])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.4, color=colors[vm], label=f"VM {vm}")

    ax.set_title("Sample Input Traces (data/planetlab.csv, 288 × 5-min ticks)", fontsize=10, fontweight="bold", color="#1E3A5F")
    ax.set_xlabel("Tick (5-minute intervals)", fontsize=8.5, color="#475569")
    ax.set_ylabel("CPU Utilization (%)", fontsize=8.5, color="#475569")
    ax.set_xlim(0, 287)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.5, ncol=2, frameon=True)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def generate_results_charts() -> tuple[Path, Path]:
    """Plot held-out forecast accuracy and policy trade-offs from verified results_improved."""
    # Chart 1: Forecast series
    by_tick: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    with Path("results_improved/forecast.csv").open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_tick[int(r["tick"])].append(
                (float(r["actual_cpu"]) * 100, float(r["forecast_cpu"]) * 100, float(r["observed_cpu"]) * 100)
            )

    ticks = sorted(by_tick)
    act = [np.mean([x[0] for x in by_tick[t]]) for t in ticks]
    lstm = [np.mean([x[1] for x in by_tick[t]]) for t in ticks]
    pers = [np.mean([x[2] for x in by_tick[t]]) for t in ticks]

    fig1, ax1 = plt.subplots(figsize=(6.0, 3.2), dpi=240)
    fig1.patch.set_facecolor("#FFFFFF")
    ax1.plot(ticks, act, color="#0F172A", lw=2.0, label="Actual Mean CPU")
    ax1.plot(ticks, lstm, color="#0284C7", lw=1.9, label="Residual LSTM (4.30 pp MAE)")
    ax1.plot(ticks, pers, color="#D97706", lw=1.4, ls="--", label="Persistence t-1 (5.42 pp MAE)")
    ax1.set_title("Held-Out Test Split Aggregate CPU (Ticks 236–287)", fontsize=10, fontweight="bold", color="#1E3A5F")
    ax1.set_xlabel("Test Tick", fontsize=8.5, color="#475569")
    ax1.set_ylabel("Mean CPU (%)", fontsize=8.5, color="#475569")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(fontsize=7.5, loc="upper right")
    ax1.tick_params(labelsize=8)
    fig1.tight_layout()
    p1 = CACHE_DIR / "chart_forecast.png"
    fig1.savefig(p1, dpi=240)
    plt.close(fig1)

    # Chart 2: Policy comparison bars (Stress 4x Energy & SLA Miss %)
    with Path("results_improved/stress/metrics.csv").open("r", newline="", encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    labels = ["First\nFit", "MBFD", "Pred\n(LSTM)", "Pred\n(Pers.)", "Pred\n(DA)"]
    energies = [float(r["modeled_energy_kwh"]) for r in srows]
    slas = [float(r["sla_miss_rate_pct"]) for r in srows]

    fig2, (ax_e, ax_s) = plt.subplots(1, 2, figsize=(6.2, 3.2), dpi=240)
    fig2.patch.set_facecolor("#FFFFFF")
    bar_cols = ["#64748B", "#9333EA", "#059669", "#DC2626", "#0284C7"]

    b1 = ax_e.bar(labels, energies, color=bar_cols, width=0.58)
    ax_e.set_title("Stress (4×) Modeled Energy (kWh)", fontsize=9.5, fontweight="bold", color="#1E3A5F")
    ax_e.set_ylim(0, 12.0)
    ax_e.grid(axis="y", ls="--", alpha=0.35)
    ax_e.tick_params(labelsize=7.5)
    for bar, v in zip(b1, energies):
        ax_e.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", fontsize=7.5, fontweight="bold")

    b2 = ax_s.bar(labels, slas, color=bar_cols, width=0.58)
    ax_s.set_title("Stress (4×) SLA Miss Rate (%)", fontsize=9.5, fontweight="bold", color="#1E3A5F")
    ax_s.set_ylim(0, 32.0)
    ax_s.grid(axis="y", ls="--", alpha=0.35)
    ax_s.tick_params(labelsize=7.5)
    for bar, v in zip(b2, slas):
        ax_s.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold")

    fig2.tight_layout()
    p2 = CACHE_DIR / "chart_policies.png"
    fig2.savefig(p2, dpi=240)
    plt.close(fig2)
    return p1, p2


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, tag: str, page_num: int) -> None:
    # Top accent strip
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    # Tag pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.28), Inches(2.1), Inches(0.30))
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_SOFT_BLUE
    pill.line.fill.background()
    tf_p = pill.text_frame
    tf_p.margin_left = tf_p.margin_right = tf_p.margin_top = tf_p.margin_bottom = Inches(0.02)
    p = tf_p.paragraphs[0]
    p.text = tag.upper()
    p.alignment = PP_ALIGN.CENTER
    p.font.name = "Segoe UI"
    p.font.size = Pt(9.5)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    # Title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.62), Inches(11.6), Inches(0.55))
    tf = tb.text_frame
    tf.margin_left = tf.margin_top = Inches(0)
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Segoe UI"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.23), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"ForeCastVM — AI-Based Workload Forecasting & Proactive VM Allocation    |    Slide {page_num}"
    fp.alignment = PP_ALIGN.RIGHT
    fp.font.name = "Segoe UI"
    fp.font.size = Pt(9)
    fp.font.color.rgb = C_MUTED


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor = C_WHITE,
    border_color: RGBColor = C_BORDER,
    accent_top: RGBColor | None = None,
) -> object:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.02
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1.0)

    if accent_top is not None:
        strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.02), Inches(y), Inches(w - 0.04), Inches(0.08))
        strip.fill.solid()
        strip.fill.fore_color.rgb = accent_top
        strip.line.fill.background()
    return card


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: list[tuple[str, int, bool, RGBColor, str]],
    line_spacing: float = 1.15,
) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    for idx, (txt, size, bold, color, font_name) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = txt
        p.line_spacing = line_spacing
        p.space_after = Pt(3)
        p.font.name = font_name
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color


def build_deck(out_pptx: Path = Path("ForeCastVM_Presentation.pptx")) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    input_chart = generate_input_chart(CACHE_DIR / "input_traces.png")
    fc_chart, pol_chart = generate_results_charts()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ── SLIDE 1: TITLE SLIDE ────────────────────────────────────────────────────
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_DARK)
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_BLUE
    accent.line.fill.background()

    add_text(
        s1,
        0.95,
        1.55,
        11.4,
        2.5,
        [
            ("FORECASTVM", 14, True, C_BLUE, "Segoe UI"),
            ("AI-Based Workload Forecasting &\nProactive VM Allocation", 40, True, C_WHITE, "Segoe UI"),
            (
                "Pure-NumPy LSTM (BPTT)  •  CloudSim Plus 6.4.3  •  Hybrid Dragonfly (DA-MBFD)  •  Standalone Desktop Simulator",
                15,
                False,
                RGBColor(0xCB, 0xD5, 0xE1),
                "Segoe UI",
            ),
        ],
        line_spacing=1.2,
    )

    badges = [
        ("4.30 pp", "Stage 1 LSTM MAE\n(vs 5.42 pp Pers.)", C_BLUE),
        ("3.68 pp", "Stage 2 Unseen Date\n(20110306 Frozen)", C_EMERALD),
        ("0.09%", "Natural SLA Misses\n(0 Migrations, DA)", C_EMERALD),
        ("15.04%", "Stress (4×) SLA Misses\n(Beats All Baselines)", C_AMBER),
    ]
    for idx, (val, desc, col) in enumerate(badges):
        bx = 0.95 + idx * 2.95
        card = add_card(s1, bx, 4.75, 2.7, 1.55, RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x33, 0x41, 0x55), col)
        add_text(
            s1,
            bx + 0.14,
            4.92,
            2.42,
            1.25,
            [
                (val, 26, True, C_WHITE, "Consolas"),
                (desc, 11, False, RGBColor(0xCB, 0xD5, 0xE1), "Segoe UI"),
            ],
        )

    # ── SLIDE 2: SYSTEM ARCHITECTURE (PROCESS FLOW) ─────────────────────────────
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, C_BG)
    add_header(s2, "System Architecture & End-to-End Pipeline", "Architecture", 2)

    stages = [
        ("1. Trace Ingestion", "fetch_trace.py", "Pinned PlanetLab 20110303\n48 VMs × 288 ticks (13,824)\nSHA-256 manifest + causal fill", C_NAVY),
        ("2. NumPy LSTM", "forecast.py", "12-step lookback, H=16\nResidual BPTT + Adam\nTrain-only Min/Max scaler", C_BLUE),
        ("3. Bridge v1", "forecast.csv", "2,496 test forecasts\nStrict no-leakage handoff\n(observed, forecast, actual)", C_EMERALD),
        ("4. CloudSim 6.4.3", "Simulator.java", "8 Hosts × 12 VM slots\nNatural (1×) & Stress (4×)\n5 policies incl. LSTM+DA", C_AMBER),
        ("5. Apps & Exports", "ForeCastVM.exe", "Tkinter live .exe simulator\nSQLite + Offline Dashboard\nAutomated verification suite", C_NAVY),
    ]
    for i, (st, mod, desc, col) in enumerate(stages):
        sx = 0.55 + i * 2.52
        add_card(s2, sx, 1.55, 2.24, 3.05, C_WHITE, C_BORDER, col)
        add_text(
            s2,
            sx + 0.12,
            1.75,
            2.0,
            2.7,
            [
                (st, 13.5, True, col, "Segoe UI"),
                (mod, 10.5, True, C_MUTED, "Consolas"),
                ("", 6, False, C_TEXT, "Segoe UI"),
                (desc, 10.5, False, C_TEXT, "Segoe UI"),
            ],
            line_spacing=1.22,
        )
        if i < 4:
            arr = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + 2.27), Inches(2.92), Inches(0.22), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_BLUE
            arr.line.fill.background()

    add_card(s2, 0.55, 4.92, 12.23, 1.92, C_WHITE, C_BORDER, C_EMERALD)
    add_text(
        s2,
        0.75,
        5.08,
        11.8,
        1.65,
        [
            ("Scientific Guarantees & Modeling Boundaries", 13, True, C_NAVY, "Segoe UI"),
            ("• Zero Future Leakage: Chronological splits (65% Train 0–186, 17% Val 187–235, 18% Test 236–287) before scaling; validation-only weight tuning.", 10.5, False, C_TEXT, "Segoe UI"),
            ("• Planner Isolation: Scheduler receives ONLY PlannerVmInput(vmId, observedCpu, forecastCpu) and prior hosts—actualCpu never leaks into placement.", 10.5, False, C_TEXT, "Segoe UI"),
            ("• Stage 1 vs Stage 2: Independent 300s CloudSim snapshot replay (logical migrations = +15s / +0.002 kWh); Stage 2 tests frozen model on unseen date 20110306.", 10.5, False, C_TEXT, "Segoe UI"),
        ],
    )

    # ── SLIDE 3: PROJECT ALGORITHM & FORMULAS (PART 1: LSTM) ──────────────────
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, C_BG)
    add_header(s3, "Project Algorithm & Mathematical Formulation (1/2): Forecasting", "Algorithms & Formulas", 3)

    add_card(s3, 0.55, 1.40, 6.25, 5.45, C_WHITE, C_BORDER, C_BLUE)
    add_text(
        s3,
        0.75,
        1.58,
        5.85,
        5.15,
        [
            ("Pure-NumPy Residual LSTM with Explicit BPTT", 14, True, C_NAVY, "Segoe UI"),
            ("For each timestep s ∈ {t−12, …, t−1} and hidden width H = 16:", 10.5, False, C_MUTED, "Segoe UI"),
            ("  z_s = x_s W_x + h_{s−1} W_h + b     (forget bias b_f = 1.0)", 11, True, C_DARK, "Consolas"),
            ("  i_s = σ(z_i),   f_s = σ(z_f),   g_s = tanh(z_g),   o_s = σ(z_o)", 11, True, C_BLUE, "Consolas"),
            ("  c_s = f_s ⊙ c_{s−1} + i_s ⊙ g_s", 11, True, C_DARK, "Consolas"),
            ("  h_s = o_s ⊙ tanh(c_s)", 11, True, C_DARK, "Consolas"),
            ("Residual Linear Output & Clamping:", 11.5, True, C_NAVY, "Segoe UI"),
            ("  ŷ_scaled(t) = x_{t−1,scaled} + h_L W_y + b_y", 11, True, C_EMERALD, "Consolas"),
            ("  ŷ(t) = clip(ŷ_scaled(t) · scale + offset, 0, 1)", 11, True, C_DARK, "Consolas"),
            ("Training & Regularization:", 11.5, True, C_NAVY, "Segoe UI"),
            ("  • Loss: L = (1/B) Σ (ŷ_scaled − y_scaled)²   (exact BPTT)", 10.5, False, C_TEXT, "Segoe UI"),
            ("  • Optimizer: Adam (lr=0.003), grad clip ∈ [−1, 1], batch=128", 10.5, False, C_TEXT, "Segoe UI"),
            ("  • Early stopping on Val MSE (patience=8, max epochs=40, seed=2026)", 10.5, False, C_TEXT, "Segoe UI"),
        ],
        line_spacing=1.18,
    )

    add_card(s3, 7.05, 1.40, 5.73, 5.45, C_WHITE, C_BORDER, C_EMERALD)
    add_text(
        s3,
        7.25,
        1.58,
        5.33,
        5.15,
        [
            ("Preprocessing, Baselines & Error Metrics", 14, True, C_NAVY, "Segoe UI"),
            ("1. Train-Only Min/Max Scaler (Zero Leakage):", 11.5, True, C_NAVY, "Segoe UI"),
            ("  offset = min(train_raw),   scale = max(train_raw) − offset", 10.5, True, C_DARK, "Consolas"),
            ("  x_scaled = (x − offset) / scale", 10.5, True, C_DARK, "Consolas"),
            ("2. Causal Missing-Value Handling:", 11.5, True, C_NAVY, "Segoe UI"),
            ("  Forward-fill inputs within VM only; never backward-fill or\n  invent target labels; skip incomplete sliding windows.", 10.5, False, C_TEXT, "Segoe UI"),
            ("3. Persistence Baseline:", 11.5, True, C_NAVY, "Segoe UI"),
            ("  ŷ_pers(t) = observed_cpu(t − 1)", 10.5, True, C_AMBER, "Consolas"),
            ("4. Forecast Evaluation Metrics (N = 2,496 test forecasts):", 11.5, True, C_NAVY, "Segoe UI"),
            ("  MAE  = (1/N) Σ |ŷ_i − y_i|        (×100 → percentage points)", 10.5, True, C_DARK, "Consolas"),
            ("  RMSE = √[ (1/N) Σ (ŷ_i − y_i)² ]  (×100 → percentage points)", 10.5, True, C_DARK, "Consolas"),
        ],
        line_spacing=1.18,
    )

    # ── SLIDE 4: PROJECT ALGORITHM & FORMULAS (PART 2: SCHEDULING & DA) ───────
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, C_BG)
    add_header(s4, "Project Algorithm & Mathematical Formulation (2/2): VM Scheduling", "Algorithms & Formulas", 4)

    add_card(s4, 0.55, 1.40, 6.10, 5.45, C_WHITE, C_BORDER, C_NAVY)
    add_text(
        s4,
        0.75,
        1.58,
        5.70,
        5.15,
        [
            ("Proactive Multi-Objective Host Score (Lower Wins)", 14, True, C_NAVY, "Segoe UI"),
            ("Projected Utilization & Power Model:", 11, True, C_NAVY, "Segoe UI"),
            ("  cand_mips = 1000 · min(1, est_cpu · m)   (m=1 natural, 4 stress)", 10, True, C_DARK, "Consolas"),
            ("  u_proj    = (planned_mips + cand_mips) / budget_h", 10, True, C_DARK, "Consolas"),
            ("  watts(h)  = 12 W (sleep)  or  idle_h + (max_h−idle_h)·min(1, u)", 10, True, C_DARK, "Consolas"),
            ("Objective Terms & Tuned Weights (0.35, 0.35, 1.80, 0.0):", 11, True, C_NAVY, "Segoe UI"),
            ("  E_term = (watts_after − watts_before) / 200", 10, True, C_BLUE, "Consolas"),
            ("  M_term = 1 if (prior_host ≠ h) else 0", 10, True, C_BLUE, "Consolas"),
            ("  S_term = max(0, u_proj − 0.80)²", 10, True, C_BLUE, "Consolas"),
            ("  U_term = min(0.80, u_proj)", 10, True, C_BLUE, "Consolas"),
            ("  Score  = w_E·E_term + w_M·M_term + w_S·S_term − w_U·U_term", 10.5, True, C_EMERALD, "Consolas"),
            ("Hysteresis Guard: Keep prior host if feasible & u_proj ≤ 0.80.", 10, False, C_TEXT, "Segoe UI"),
        ],
        line_spacing=1.18,
    )

    add_card(s4, 6.88, 1.40, 5.90, 5.45, C_WHITE, C_BORDER, C_AMBER)
    add_text(
        s4,
        7.08,
        1.58,
        5.50,
        5.15,
        [
            ("CloudSim Contention & Hybrid PREDICTIVE_DA", 14, True, C_NAVY, "Segoe UI"),
            ("Realized CloudSim Plus Execution (per 300s interval):", 11, True, C_NAVY, "Segoe UI"),
            ("  contention_h = min(1, budget_h / realized_load_h)", 10, True, C_DARK, "Consolas"),
            ("  eff_vm_mips  = max(10, 1000 · contention_h)", 10, True, C_DARK, "Consolas"),
            ("  work_MI      = round(actual_demand_mips × 300)", 10, True, C_DARK, "Consolas"),
            ("  elapsed_s    = cloudlet_finish + 15s (if migrated)", 10, True, C_DARK, "Consolas"),
            ("  energy_kWh   = Σ(watts·300 / 3,600,000) + 0.002·migrations", 10, True, C_DARK, "Consolas"),
            ("Hybrid PREDICTIVE_DA (LSTM + MM + Dragonfly):", 11, True, C_NAVY, "Segoe UI"),
            ("  1. Rank descending by forecast_cpu; initial hysteresis/MBFD.", 10, False, C_TEXT, "Segoe UI"),
            ("  2. Hotspot VMs: hosts with u > 0.80 or u < 0.25.", 10, False, C_TEXT, "Segoe UI"),
            ("  3. Discrete DA search (pop=12, iters=20):", 10, False, C_TEXT, "Segoe UI"),
            ("     ΔP_{t+1} = sS + aA + cC + fF + eE + wΔP_t", 10, True, C_AMBER, "Consolas"),
        ],
        line_spacing=1.18,
    )

    # ── SLIDE 5: IMPLEMENTATION (SOURCE CODE SNIPPETS) ──────────────────────────
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, C_BG)
    add_header(s5, "Implementation: Key Source Code Snippets", "Implementation", 5)

    # Left: Python LSTM Forward & BPTT
    add_card(s5, 0.55, 1.38, 6.05, 5.50, C_DARK, RGBColor(0x33, 0x41, 0x55), C_BLUE)
    add_text(
        s5,
        0.72,
        1.52,
        5.75,
        5.25,
        [
            ("forecast.py — Residual LSTM Forward & BPTT Backward", 11.5, True, C_SOFT_BLUE, "Segoe UI"),
            (
                "for s in range(self.lookback):\n"
                "    z = x_arr[:, s, :] @ W_x + h_t @ W_h + b\n"
                "    i_g, f_g = sigmoid(z[:, :H]), sigmoid(z[:, H:2*H])\n"
                "    g_g, o_g = np.tanh(z[:, 2*H:3*H]), sigmoid(z[:, 3*H:])\n"
                "    c_next = f_g * c_t + i_g * g_g\n"
                "    h_next = o_g * np.tanh(c_next)\n"
                "    steps.append((x_s, h_t, c_t, i_g, f_g, g_g, o_g, tanh_c))\n"
                "    h_t, c_t = h_next, c_next\n"
                "y_hat = (h_t @ W_y + b_y).reshape(-1)\n"
                "if self.residual: y_hat = y_hat + x_arr[:, -1, 0]\n"
                "\n"
                "# Exact BPTT reverse pass\n"
                "for x_s, h_p, c_p, i_g, f_g, g_g, o_g, tc in reversed(steps):\n"
                "    dc = dc_next + dh_next * o_g * (1.0 - tc * tc)\n"
                "    dz = np.concatenate([\n"
                "        dc*g_g*i_g*(1-i_g), dc*c_p*f_g*(1-f_g),\n"
                "        dc*i_g*(1-g_g*g_g), dh_next*tc*o_g*(1-o_g)], axis=1)\n"
                "    dW_x += x_s.T @ dz; dW_h += h_p.T @ dz",
                8.8,
                False,
                C_CODE_TEXT,
                "Consolas",
            ),
        ],
        line_spacing=1.12,
    )

    # Top Right: Java CloudSim Scoring
    add_card(s5, 6.80, 1.38, 5.98, 2.68, C_DARK, RGBColor(0x33, 0x41, 0x55), C_EMERALD)
    add_text(
        s5,
        6.97,
        1.50,
        5.68,
        2.45,
        [
            ("Simulator.java — CloudSim Plus 6.4.3 Score & Routing", 11.5, True, C_SOFT_GREEN, "Segoe UI"),
            (
                "double projUtil = (plannedMips + candMips) / LOGICAL_BUDGETS[h];\n"
                "double energyTerm = (wattsAfter - wattsBefore) / 200.0;\n"
                "double migTerm = (priorHost != null && priorHost != h) ? 1.0 : 0.0;\n"
                "double slaRisk = Math.pow(Math.max(0.0, projUtil - 0.80), 2.0);\n"
                "return weights.energy()*energyTerm + weights.migration()*migTerm\n"
                "     + weights.slaRisk()*slaRisk - weights.utilization()*min(0.8,u);\n"
                "// Route VmSimple to planned host via VmAllocationPolicySimple",
                8.8,
                False,
                C_CODE_TEXT,
                "Consolas",
            ),
        ],
        line_spacing=1.14,
    )

    # Bottom Right: Desktop App Rebalancer
    add_card(s5, 6.80, 4.20, 5.98, 2.68, C_DARK, RGBColor(0x33, 0x41, 0x55), C_AMBER)
    add_text(
        s5,
        6.97,
        4.32,
        5.68,
        2.45,
        [
            ("desktop_app.py — Host-Level Hysteresis & Rebalance", 11.5, True, C_SOFT_AMBER, "Segoe UI"),
            (
                "if prior_total_mips[prev] / LOGICAL_BUDGETS[prev] <= hysteresis:\n"
                "    chosen = prev   # Keep VM only if whole host stays healthy\n"
                "# Proactive MM rebalance: offload >85% hosts to least-loaded host\n"
                "while utils[src_h] > 0.85:\n"
                "    dst_h = min(feasible_hosts, key=lambda h: utils[h])\n"
                "    move_best_vm(src_h, dst_h)  # Uses Host 7, eliminates red",
                8.8,
                False,
                C_CODE_TEXT,
                "Consolas",
            ),
        ],
        line_spacing=1.14,
    )

    # ── SLIDE 6: INPUT & OUTPUT (SCREENSHOTS) ───────────────────────────────────
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, C_BG)
    add_header(s6, "System Input & Live Output (Screenshots)", "Input & Output", 6)

    # Left: Input Trace + Bridge Sample
    add_card(s6, 0.55, 1.38, 5.35, 5.50, C_WHITE, C_BORDER, C_BLUE)
    add_text(
        s6,
        0.72,
        1.52,
        5.0,
        0.4,
        [("INPUT: Pinned PlanetLab 20110303 (13,824 rows)", 12, True, C_NAVY, "Segoe UI")],
    )
    s6.shapes.add_picture(str(input_chart), Inches(0.68), Inches(1.92), width=Inches(5.08))

    add_card(s6, 0.72, 4.82, 5.00, 1.90, C_DARK, RGBColor(0x33, 0x41, 0x55))
    add_text(
        s6,
        0.84,
        4.90,
        4.76,
        1.75,
        [
            ("Normalized Input (data/planetlab.csv) → Bridge CSV v1", 9.5, True, C_SOFT_BLUE, "Segoe UI"),
            (
                "tick,vm_id,cpu_fraction   | tick,vm_id,observed,forecast,actual\n"
                "0,0,0.24                  | 236,0,0.310000,0.274818,0.290000\n"
                "0,1,0.11                  | 236,1,0.090000,0.084297,0.190000\n"
                "0,2,0.02                  | 236,2,0.060000,0.028078,0.020000",
                8.2,
                False,
                C_CODE_TEXT,
                "Consolas",
            ),
        ],
    )

    # Right: Output Desktop Simulator Screenshot
    add_card(s6, 6.10, 1.38, 6.68, 5.50, C_WHITE, C_BORDER, C_EMERALD)
    add_text(
        s6,
        6.27,
        1.52,
        6.35,
        0.4,
        [("OUTPUT: ForeCastVM.exe Interactive Simulator (8/8 Active, 0 Overload)", 12, True, C_NAVY, "Segoe UI")],
    )
    if DESKTOP_SHOT.exists():
        # Preserve aspect ratio inside 6.40 x 4.40 box
        with Image.open(DESKTOP_SHOT) as im:
            iw, ih = im.size
        box_w, box_h = 6.42, 4.55
        scale = min(box_w / iw, box_h / ih)
        pw, ph = iw * scale, ih * scale
        s6.shapes.add_picture(str(DESKTOP_SHOT), Inches(6.23), Inches(2.00), width=Inches(pw), height=Inches(ph))
    add_text(
        s6,
        6.27,
        5.55,
        6.35,
        1.20,
        [
            ("Key Visual Output Highlights:", 10.5, True, C_NAVY, "Segoe UI"),
            ("• Real-time 8-host utilization bars (Host 0–7), 48 VM tiles, wattage (W), & gold migration borders.", 9.5, False, C_TEXT, "Segoe UI"),
            ("• Under 3.0× stress: 8/8 active hosts, 0 overloaded at tick 287, SLA miss rate cut to 1.80%.", 9.5, False, C_TEXT, "Segoe UI"),
        ],
    )

    # ── SLIDE 7: TESTED RESULTS (CHARTS & KPIs) ─────────────────────────────────
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, C_BG)
    add_header(s7, "Tested Results: Forecasting & CloudSim Plus 6.4.3", "Tested Results", 7)

    kpis = [
        ("4.30 pp", "Stage 1 LSTM MAE (vs 5.42 pp)", C_BLUE),
        ("3.68 pp", "Stage 2 Unseen Date MAE (20110306)", C_EMERALD),
        ("0.09% / 0", "Natural SLA Misses / Migrations (DA)", C_EMERALD),
        ("15.04% / 4", "Stress (4×) SLA Misses / Migrations", C_AMBER),
    ]
    for idx, (v, lbl, col) in enumerate(kpis):
        kx = 0.55 + idx * 3.12
        add_card(s7, kx, 1.38, 2.90, 1.15, C_WHITE, C_BORDER, col)
        add_text(
            s7,
            kx + 0.14,
            1.52,
            2.62,
            0.95,
            [(v, 20, True, col, "Consolas"), (lbl, 9.5, False, C_MUTED, "Segoe UI")],
        )

    add_card(s7, 0.55, 2.72, 6.00, 4.18, C_WHITE, C_BORDER)
    s7.shapes.add_picture(str(fc_chart), Inches(0.65), Inches(2.85), width=Inches(5.80))
    add_text(
        s7,
        0.72,
        6.10,
        5.65,
        0.70,
        [
            ("• Residual LSTM cuts MAE by 20.7% (5.42 → 4.30 pp) and RMSE by 25.0% (10.65 → 7.99 pp) on Stage 1, and generalizes to 3.68 pp on unseen 20110306.", 9.2, False, C_TEXT, "Segoe UI")
        ],
    )

    add_card(s7, 6.75, 2.72, 6.03, 4.18, C_WHITE, C_BORDER)
    s7.shapes.add_picture(str(pol_chart), Inches(6.85), Inches(2.85), width=Inches(5.83))
    add_text(
        s7,
        6.92,
        6.10,
        5.65,
        0.70,
        [
            ("• On 4× Stress, Improved LSTM & LSTM+DA achieve the lowest SLA miss rate (15.04% vs MBFD 17.40%, First Fit 27.76%) with 99.8% fewer migrations than MBFD (4 vs 1,801).", 9.2, False, C_TEXT, "Segoe UI")
        ],
    )

    # ── SLIDE 8: SIDE-BY-SIDE COMPARISON TABLE (OURS VS BASELINE) ───────────────
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, C_BG)
    add_header(s8, "Result Comparison: ForeCastVM vs. Baseline Project (DA-MBFD)", "Comparison", 8)

    rows_data = [
        ["Dimension / Metric", "Baseline Paper (Rashmi et al., 2024 — DA-MBFD)", "ForeCastVM (Ours — Stage 1 Improved + DA)"],
        ["Optimization Paradigm", "Reactive: MBFD + MM thresholds + Dragonfly migration", "Proactive: NumPy Residual LSTM + Hysteresis + DA-MBFD"],
        ["CPU Demand Forecasting", "None (reactive threshold-only detection)", "4.30 pp MAE (Stage 1) | 3.68 pp MAE (Unseen 20110306)"],
        ["Workload Dataset", "Synthetic/internal simulation (no public trace)", "Pinned real PlanetLab 20110303 + Unseen 20110306"],
        ["Simulation Scale", "20–500 PMs, 100–2,500 VMs (continuous)", "8 Hosts × 12 slots, 48 VMs (CloudSim Plus 6.4.3)"],
        ["Energy Saved vs. MBFD", "6.77% – 8.60% reduction (Table 3: 8.44–19.01 kWh)", "41.84% Natural (3.78 vs 6.51 kWh) | 31.27% Stress (6.95 vs 10.11 kWh)"],
        ["Migration Reduction vs. MBFD", "7.02% – 8.92% reduction (35–870 vs 39–935)", "100% Natural (0 vs 1,506) | 99.78% Stress (4 vs 1,801)"],
        ["SLA Miss / Violation Gain", "6.98% – 7.86% improvement over MBFD baselines", "0.09% Natural (95.6% lower vs MBFD 2.08%) | 15.04% Stress (beats MBFD 17.40% & First Fit 27.76%)"],
        ["Unseen-Date Generalization", "Not evaluated", "Verified on 20110306 (0.00% Natural SLA miss with DA; 16.50%–17.06% Stress)"],
        ["Interactive Tooling & Exports", "Academic tables & figures only", "ForeCastVM.exe live desktop simulator, SQLite, Offline HTML, 7/7 tests"],
    ]

    tbl_shape = s8.shapes.add_table(len(rows_data), 3, Inches(0.55), Inches(1.38), Inches(12.23), Inches(5.52))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(2.55)
    tbl.columns[1].width = Inches(4.68)
    tbl.columns[2].width = Inches(5.00)

    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.10)
            cell.margin_top = cell.margin_bottom = Inches(0.05)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = C_NAVY if c_idx < 2 else C_EMERALD
            elif c_idx == 2:
                cell.fill.fore_color.rgb = C_SOFT_GREEN if r_idx in (5, 6, 7) else RGBColor(0xF0, 0xFD, 0xFA)
            else:
                cell.fill.fore_color.rgb = C_WHITE if r_idx % 2 == 1 else RGBColor(0xF8, 0xFA, 0xFC)

            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = "Segoe UI"
            if r_idx == 0:
                p.font.size = Pt(11)
                p.font.bold = True
                p.font.color.rgb = C_WHITE
            elif c_idx == 0:
                p.font.size = Pt(10)
                p.font.bold = True
                p.font.color.rgb = C_NAVY
            else:
                p.font.size = Pt(9.8)
                p.font.bold = (c_idx == 2 and r_idx in (5, 6, 7))
                p.font.color.rgb = C_TEXT

    # ── SLIDE 9: SUMMARY (THREE COLUMNS) ────────────────────────────────────────
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, C_BG)
    add_header(s9, "Summary & Key Engineering Takeaways", "Conclusion", 9)

    cols_summary = [
        (
            "Accurate Forecasting",
            C_BLUE,
            [
                "• Pure-NumPy Residual LSTM with exact BPTT (no heavy ML frameworks).",
                "• Beats persistence baseline by 20.7% on MAE (4.30 vs 5.42 pp) and 25.0% on RMSE.",
                "• Frozen checkpoint generalizes cleanly to unseen date 20110306 (3.68 vs 4.67 pp).",
            ],
        ),
        (
            "Better Energy & SLA Balance",
            C_EMERALD,
            [
                "• Natural (1×): PREDICTIVE_DA cuts SLA misses to 0.09% with 0 migrations & 41.8% less energy than MBFD.",
                "• Stress (4×): Lowest SLA misses (15.04%) across all baselines with only 4 migrations.",
                "• Outperforms basepaper.pdf's reactive gains by 4×–11× in relative energy & migration savings over MBFD.",
            ],
        ),
        (
            "Verified & Deliverable Ready",
            C_AMBER,
            [
                "• Zero test leakage: chronological splits + validation-only weight tuning + separated PlannerVmInput.",
                "• Standalone ForeCastVM.exe desktop app with balanced 8-host live simulation.",
                "• 7/7 unit tests, verify_run.py SQLite/CSV reconciliation, and offline HTML dashboards pass.",
            ],
        ),
    ]
    for i, (heading, col, bullets) in enumerate(cols_summary):
        cx = 0.55 + i * 4.18
        add_card(s9, cx, 1.50, 3.88, 5.15, C_WHITE, C_BORDER, col)
        lines = [(heading, 15, True, col, "Segoe UI"), ("", 6, False, C_TEXT, "Segoe UI")]
        for b in bullets:
            lines.append((b, 11, False, C_TEXT, "Segoe UI"))
            lines.append(("", 4, False, C_TEXT, "Segoe UI"))
        add_text(s9, cx + 0.18, 1.75, 3.52, 4.70, lines, line_spacing=1.22)

    prs.save(out_pptx)
    print(f"Generated {out_pptx} ({out_pptx.stat().st_size:,} bytes, {len(prs.slides)} slides)")
    return out_pptx


if __name__ == "__main__":
    build_deck()
