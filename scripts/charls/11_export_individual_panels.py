from __future__ import annotations
# -*- coding: utf-8 -*-
r"""
Export every panel of Figures 1-7 and Supplementary Figures S1-S2 as its own
standalone, publication-grade 600-DPI PNG + editable vector PDF using pure Python
Matplotlib directly from local cohort data/results (ZERO AI image generation,
ZERO image cropping).

Output directory:
  <STUDY_ROOT>/figures/individual_panels/
"""

import json
import math
import os
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import chi2

warnings.filterwarnings("ignore")

PROJ = Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2]))
ELSA_DIR = PROJ / "elsa_validation"
OUT_DIR = PROJ / "figures" / "individual_panels"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJ / "scripts"))
import survival_utils as su  # noqa: E402

COVS_15 = [
    "age15", "female", "rural", "educ_hi", "married", "smoke", "drink",
    "bmi15", "base_ht_cm", "comorb", "arth15", "prior_fall15",
    "back_waist_pain15", "poor_vision15", "short_sleep15",
]


def load_charls_main() -> pd.DataFrame:
    df = pd.read_csv(PROJ / "data" / "cohort_strict_main.csv")
    df["g_hl"] = (df["exp_group"] == 1).astype(float)
    df["g_ps"] = (df["exp_group"] == 2).astype(float)
    df["g_both"] = (df["exp_group"] == 3).astype(float)
    df["both_flag"] = ((df["hl_pos"] == 1) & (df["psarc3"] == 1)).astype(float)
    df.loc[df["hl_pos"].isna() | df["psarc3"].isna(), "both_flag"] = np.nan
    provs = sorted(df["province_cn"].dropna().unique().tolist())
    p2f = {p: f"Fold_{i % 5}" for i, p in enumerate(provs)}
    df["prov_fold"] = df["province_cn"].map(p2f)
    return df


def save_panel(fig, stem: str):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem} (.png 600 DPI + .pdf vector)")


def _p_eq(p: float) -> str:
    ps = su.fmt_p(p)
    return f"P {ps}" if ps.startswith("<") else f"P = {ps}"


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    k1, k2, k3 = knots
    def pos_cube(v):
        return np.maximum(v, 0.0) ** 3
    s = (pos_cube(x - k1) - pos_cube(x - k2) * (k3 - k1) / (k3 - k2)
         + pos_cube(x - k3) * (k2 - k1) / (k3 - k2)) / ((k3 - k1) ** 2)
    return np.column_stack([x, s])


# ==============================================================================
# FIGURE 1: Standalone Panels 1A (Timeline), 1B (CHARLS Flow), 1C (ELSA Flow)
# ==============================================================================
def export_figure1_panels():
    print("[1/7] Exporting Figure 1A, 1B, 1C...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
    })

    # --- Panel 1A: Synchronized Dual-Cohort Timeline ---
    W, H = 14.2, 2.70
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def rbox(a, left, top, w, h, fc, ec, lw=1.35, r=0.06, H_ref=H):
        patch = mpatches.FancyBboxPatch(
            (left, H_ref - top - h), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        a.add_patch(patch)

    def mtext(a, x, y_top, txt, size=9.0, bold=False, color="#0F172A", ha="left", va="top", H_ref=H):
        a.text(x, H_ref - y_top, txt, fontsize=size, fontweight=("bold" if bold else "normal"),
               color=color, ha=ha, va=va, zorder=5, linespacing=1.20)

    mtext(ax, 0.15, 0.08, "Synchronized Two-Stage Landmark Prospective Design Across China (CHARLS) and the UK (ELSA)",
          size=12.4, bold=True, color="#0F172A")

    # Row 1: CHARLS
    rbox(ax, 0.15, 0.46, 5.95, 1.00, "#F3F8FC", "#2B5C8F")
    rbox(ax, 6.25, 0.46, 7.80, 1.00, "#FDF2F2", "#B92B27")
    mtext(ax, 0.28, 0.54, "China Discovery — CHARLS Exposure (2011–2015, 4-yr HL + AWGS 2019)", size=8.4, bold=True, color="#2B5C8F")
    mtext(ax, 6.38, 0.54, "Prospective Follow-up (2015–2023; Median 6.00 yr; Waves 4–6 + 2020 Exit)", size=8.4, bold=True, color="#B92B27")
    y1 = 0.96
    ax.plot([0.85, 13.30], [H - y1, H - y1], color="#1E3A5F", lw=2.1, zorder=3)
    for wx, col, ms, lbl, bld in [
        (0.85, "#2B5C8F", 8.5, "W1 (2011)", False),
        (2.95, "#2B5C8F", 8.5, "W2 (2013)", False),
        (5.15, "#2B5C8F", 11.2, "W3 (2015) Landmark", True),
        (7.85, "#B92B27", 8.5, "W4 (2018)", False),
        (10.55, "#B92B27", 8.5, "W5 (2020 + Exit)", False),
        (13.30, "#B92B27", 8.5, "W6 (2021–2023)", False),
    ]:
        ax.plot([wx], [H - y1], marker="o", markersize=ms, markerfacecolor=col,
                markeredgecolor="white", markeredgewidth=1.4, zorder=4)
        mtext(ax, wx, y1 + 0.15, lbl, size=8.0, bold=bld, color="#0F172A", ha="center", va="top")

    # Row 2: ELSA
    rbox(ax, 0.15, 1.56, 5.95, 1.00, "#ECFAF5", "#0D8A6A")
    rbox(ax, 6.25, 1.56, 7.80, 1.00, "#FFF9EB", "#C98212")
    mtext(ax, 0.28, 1.64, "UK External Validation — ELSA Exposure (2004–2008, 4-yr HL + EWGSOP2)", size=8.3, bold=True, color="#0D8A6A")
    mtext(ax, 6.38, 1.64, "Prospective Follow-up From Exposure Completion (2008–2024; Median 10.00 yr; W5–W11)", size=8.2, bold=True, color="#C98212")
    y2 = 2.06
    ax.plot([1.20, 13.30], [H - y2, H - y2], color="#334155", lw=2.1, zorder=3)
    for wx, col, ms, lbl, bld in [
        (1.20, "#0D8A6A", 8.8, "W2 Nurse (2004–05)", False),
        (4.85, "#0D8A6A", 11.2, "W4 Landmark (2008–09)", True),
        (7.30, "#C98212", 8.2, "W5–W6 (ONS)", False),
        (9.30, "#C98212", 8.2, "W7–W8", False),
        (11.30, "#C98212", 8.2, "W9–W10", False),
        (13.30, "#C98212", 9.0, "W11 (2023–24)", True),
    ]:
        ax.plot([wx], [H - y2], marker="o", markersize=ms, markerfacecolor=col,
                markeredgecolor="white", markeredgewidth=1.4, zorder=4)
        mtext(ax, wx, y2 + 0.15, lbl, size=8.0, bold=bld, color="#0F172A", ha="center", va="top")

    save_panel(fig, "Figure1A_Study_Timeline")

    # Helper for flowcharts 1B and 1C
    def draw_flowchart(title, title_col, steps, fin_txt, fin_fc, fin_ec, fin_tc, stem):
        Wf, Hf = 8.4, 5.0
        fig_f, ax_f = plt.subplots(figsize=(Wf, Hf))
        ax_f.set_xlim(0, Wf)
        ax_f.set_ylim(0, Hf)
        ax_f.axis("off")

        def fb(left, top, w, h, txt, fc="#FFFFFF", ec="#334155", lw=1.05, size=8.5, bold=False, color="#0F172A", ha="center"):
            rbox(ax_f, left, top, w, h, fc, ec, lw=lw, r=0.07, H_ref=Hf)
            tx = left + w / 2.0 if ha == "center" else left + 0.12
            ax_f.text(tx, Hf - top - h / 2.0, txt, fontsize=size,
                      fontweight=("bold" if bold else "normal"),
                      color=color, ha=ha, va="center", zorder=5, linespacing=1.22)

        def farr(x1, y1_t, x2, y2_t, lw=1.2):
            ax_f.annotate(
                "", xy=(x2, Hf - y2_t), xytext=(x1, Hf - y1_t),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=lw, mutation_scale=11, shrinkA=0, shrinkB=0),
                zorder=4
            )

        mtext(ax_f, 0.15, 0.08, title, size=11.6, bold=True, color=title_col, H_ref=Hf)
        ys = [0.46, 1.34, 2.22, 3.10]
        y_fin = 4.16
        h_box, h_fin = 0.52, 0.66
        xl, wl = 0.15, 4.45
        xr, wr = 4.88, 3.37
        for idx, (ltxt, rtxt) in enumerate(steps):
            y0 = ys[idx]
            y_next = ys[idx + 1] if idx < 3 else y_fin
            fb(xl, y0, wl, h_box, ltxt, size=8.5)
            farr(xl + wl / 2, y0 + h_box, xl + wl / 2, y_next)
            ym = (y0 + h_box + y_next) / 2.0
            fb(xr, ym - 0.25, wr, 0.50, rtxt, fc="#FFF9EB", ec="#C98212", size=7.8, color="#334155", ha="left")
            farr(xl + wl / 2, ym, xr, ym, lw=1.1)
        fb(xl, y_fin, 8.10, h_fin, fin_txt, fc=fin_fc, ec=fin_ec, lw=1.6, size=9.2, bold=True, color=fin_tc)
        save_panel(fig_f, stem)

    draw_flowchart(
        "China Discovery Cohort — CHARLS (Age ≥60, 2011–2023)", "#2B5C8F",
        [
            ("CHARLS 2015 Health & Harmonized Match (n = 20,967)", "Excluded: Age <60 or missing (11,173);\nPrior hip fracture (454)"),
            ("Aged ≥60 yrs, No Prior Hip Fracture (n = 9,340)", "Excluded: <2 valid measured heights (2,111)"),
            ("≥2 Valid Measured Heights 2011–2015 (n = 7,229)", "Excluded: Missing prior fracture history (910)"),
            ("Complete Prior Hip Fracture History (n = 6,319)", "Excluded: Missing PS (788); No follow-up (52)"),
        ],
        "CHARLS Primary Older-Adult Cohort (Age ≥60): n = 5,479 (Median follow-up 6.00 yr)",
        "#EBF3FA", "#2B5C8F", "#1E3A5F", "Figure1B_CHARLS_Flowchart"
    )

    draw_flowchart(
        "UK External Validation Cohort — ELSA (Age ≥60, 2004–2024)", "#0D8A6A",
        [
            ("ELSA Wave 4 Interviewed Cohort (n = 11,050)", "Excluded: Age <60 yrs (3,729);\nPrior hip fracture (146)"),
            ("Aged ≥60 yrs, No Prior Hip Fracture (n = 7,175)", "Excluded: <2 valid nurse heights W2/W4 (3,120)"),
            ("≥2 Valid Nurse Heights W2→W4 (n = 4,055)", "Excluded: Missing W4 EWGSOP2 status (47)"),
            ("Classifiable W4 Possible Sarcopenia (n = 4,008)", "Excluded: No post-exposure follow-up (129)"),
        ],
        "ELSA Primary W4 External Validation Cohort: n = 3,879 (Median follow-up 10.00 yr)",
        "#ECFAF5", "#0D8A6A", "#0D8A6A", "Figure1C_ELSA_Flowchart"
    )


# ==============================================================================
# FIGURE 2: Standalone Panels 2A (CHARLS CIF + Risk Table), 2B (RCS)
# ==============================================================================
def export_figure2_panels():
    print("[2/7] Exporting Figure 2A, 2B...")
    su.set_pub_style()
    df = load_charls_main()
    d3 = df[["t_hip", "e_hip", "s_hip", "g_hl", "g_ps", "g_both"] + COVS_15].dropna().copy()
    m3 = su.fit_cox(d3, "t_hip", "e_hip", ["g_hl", "g_ps", "g_both"] + COVS_15)
    fg3 = su.fit_fine_gray(d3, "t_hip", "s_hip", ["g_hl", "g_ps", "g_both"] + COVS_15)
    inter_cox = su.additive_interaction(m3["beta"], m3["cov"], 0, 1, 2)

    # Panel 2A
    fig = plt.figure(figsize=(6.8, 5.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.35], hspace=0.06)
    axA = fig.add_subplot(gs[0, 0])
    axRisk = fig.add_subplot(gs[1, 0], sharex=axA)
    for g in [0, 1, 2, 3]:
        sub = df[df["exp_group"] == g]
        ts, cifs = su.aalen_johansen_cif(sub["t_hip"].to_numpy(), sub["s_hip"].to_numpy())
        m7 = ts <= 7.0
        t_plot = np.append(ts[m7], 7.0)
        c_plot = np.append(cifs[m7] * 100.0, cifs[m7][-1] * 100.0)
        axA.step(t_plot, c_plot, where="post", color=su.PALETTE_4[g],
                 lw=(2.5 if g == 3 else 1.8), ls=("-" if g in (0, 3) else "--"), label=su.LABELS_4[g])
    axA.set_xlim(-0.35, 7.25)
    axA.set_ylim(0, 9.2)
    axA.set_ylabel("Cumulative Incidence of Hip Fracture (%)")
    axA.set_title("Competing-Risk Cumulative Incidence (Aalen–Johansen)", loc="left", fontsize=11, fontweight="bold")
    axA.grid(axis="y", ls=":", alpha=0.4)
    axA.legend(loc="upper left", fontsize=8.3)
    hr_b, lo_b, hi_b, pv_b = m3["res"]["g_both"][:4]
    shr_b, slo_b, shi_b, spv_b = fg3["res"]["g_both"][:4]
    axA.text(
        0.15, 5.25,
        f"Both vs. Neither (15-Covariate Adjusted):\n"
        f"• Cox aHR = {hr_b:.2f} (95% CI {lo_b:.2f}–{hi_b:.2f}), {_p_eq(pv_b)}\n"
        f"• Fine–Gray sHR = {shr_b:.2f} (95% CI {slo_b:.2f}–{shi_b:.2f}), {_p_eq(spv_b)}\n"
        f"• Additive RERI = {inter_cox['RERI']:.2f} ({_p_eq(inter_cox['RERI_p'])})",
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.95)
    )
    plt.setp(axA.get_xticklabels(), visible=False)

    risk_ticks = [0, 1, 2, 3, 4, 5, 6, 7]
    axRisk.set_xlim(-0.35, 7.25)
    axRisk.set_ylim(-0.5, 3.8)
    axRisk.set_xticks(risk_ticks)
    axRisk.set_xlabel("Follow-up Time Since 2015 Landmark Baseline (Years)")
    axRisk.set_yticks([3, 2, 1, 0])
    axRisk.set_yticklabels(["Neither", "HL Only", "PS Only", "Both"], fontsize=8.2)
    axRisk.tick_params(axis="y", length=0, pad=6)
    for sp in ["top", "right", "left"]:
        axRisk.spines[sp].set_visible(False)
    for idx_r, g in enumerate([0, 1, 2, 3]):
        y_pos = 3 - idx_r
        sub_t = df.loc[df["exp_group"] == g, "t_hip"].to_numpy()
        for xt in risk_ticks:
            nr = int(np.sum(sub_t >= xt))
            axRisk.text(xt, y_pos, f"{nr:,}", ha="center", va="center", fontsize=8.0,
                        color=su.PALETTE_4[g], fontweight=("bold" if g == 3 else "normal"))
    axRisk.set_title("Number at Risk", loc="left", fontsize=8.5, fontweight="bold", pad=2)
    save_panel(fig, "Figure2A_CHARLS_HipFracture_CIF")

    # Panel 2B: RCS
    fig, axB = plt.subplots(figsize=(6.2, 5.4))
    d_rcs = df[["t_hip", "e_hip", "hl_rate_cmyr", "psarc3"] + COVS_15].dropna().copy()
    lo_x, hi_x = d_rcs["hl_rate_cmyr"].quantile(0.01), d_rcs["hl_rate_cmyr"].quantile(0.99)
    x_clip = d_rcs["hl_rate_cmyr"].clip(lo_x, hi_x).to_numpy()
    knots = np.quantile(x_clip, [0.10, 0.50, 0.90])
    B = rcs_basis(x_clip, knots)
    d_rcs["hl_lin"] = B[:, 0]
    d_rcs["hl_spl"] = B[:, 1]
    d_rcs["ps_x_lin"] = d_rcs["psarc3"] * d_rcs["hl_lin"]
    d_rcs["ps_x_spl"] = d_rcs["psarc3"] * d_rcs["hl_spl"]
    rcs_cols = ["hl_lin", "hl_spl", "psarc3", "ps_x_lin", "ps_x_spl"]
    m_rcs = su.fit_cox(d_rcs, "t_hip", "e_hip", rcs_cols + COVS_15)
    b_rcs = m_rcs["beta"][:5]
    cov_rcs = m_rcs["cov"][:5, :5]
    chi_nl = float(b_rcs[[1, 4]] @ np.linalg.inv(cov_rcs[np.ix_([1, 4], [1, 4])]) @ b_rcs[[1, 4]])
    p_nl = float(1.0 - chi2.cdf(chi_nl, df=2))
    chi_ov = float(b_rcs[[0, 1, 3, 4]] @ np.linalg.inv(cov_rcs[np.ix_([0, 1, 3, 4], [0, 1, 3, 4])]) @ b_rcs[[0, 1, 3, 4]])
    p_ov = float(1.0 - chi2.cdf(chi_ov, df=4))

    grid = np.linspace(-0.5, min(2.0, hi_x), 150)
    Bg = rcs_basis(grid, knots)
    B0 = rcs_basis(np.array([0.0]), knots)[0]
    v_ref = np.array([B0[0], B0[1], 0.0, 0.0, 0.0])
    for ps_val, col, lbl in [(0.0, "#2B5C8F", "No Possible Sarcopenia"), (1.0, "#C0392B", "Possible Sarcopenia (AWGS 2019)")]:
        hrs, los, his = [], [], []
        for row_b in Bg:
            v = np.array([row_b[0], row_b[1], ps_val, ps_val * row_b[0], ps_val * row_b[1]])
            diff = v - v_ref
            est = float(diff @ b_rcs)
            se = math.sqrt(max(0.0, float(diff @ cov_rcs @ diff)))
            hrs.append(math.exp(est))
            los.append(math.exp(est - 1.96 * se))
            his.append(math.exp(est + 1.96 * se))
        axB.plot(grid, hrs, color=col, lw=2.3, label=lbl)
        axB.fill_between(grid, los, his, color=col, alpha=0.14)
    axB.axhline(1.0, color="#718096", ls="--", lw=1.0)
    axB.axvline(0.5, color="#D68910", ls=":", lw=1.3)
    axB.text(0.54, 3.25, "Threshold:\n0.5 cm/yr\n(≈2 cm/4 yr)", fontsize=8.0, color="#B9770E", va="top")
    axB.set_xlim(-0.5, min(2.0, hi_x))
    axB.set_ylim(0.3, 4.8)
    axB.set_xlabel("Annualized Measured Height Loss Rate, 2011–2015 (cm/year)")
    axB.set_ylabel("Adjusted Hazard Ratio for Hip Fracture (95% CI)")
    axB.set_title("Restricted Cubic Spline Dose–Response Curve", loc="left", fontsize=11, fontweight="bold")
    axB.grid(axis="y", ls=":", alpha=0.4)
    axB.legend(loc="upper left", fontsize=8.5)
    axB.text(
        -0.44, 3.55,
        f"Reference: 0.0 cm/yr & No Sarcopenia\nP for overall = {su.fmt_p(p_ov)}\nP for nonlinearity = {su.fmt_p(p_nl)}",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.9)
    )
    save_panel(fig, "Figure2B_CHARLS_RCS_DoseResponse")


# ==============================================================================
# FIGURE 3: Standalone Panels 3A (ADL), 3B (Mortality), 3C (Falls)
# ==============================================================================
def export_figure3_panels():
    print("[3/7] Exporting Figure 3A, 3B, 3C...")
    su.set_pub_style()
    df = load_charls_main()
    cfgs = [
        ("Figure4A_CHARLS_ADL_Disability_CIF", "Incident 6-Item ADL Disability", df[df["t_adl"].notna()], "t_adl", "e_adl", "s_adl", True, "Cumulative Incidence (%)", 58),
        ("Figure4B_CHARLS_AllCause_Mortality_KM", "All-Cause Mortality", df[df["t_dth"].notna()], "t_dth", "e_dth", "e_dth", False, "Cumulative Mortality (%)", 38),
        ("Figure4C_CHARLS_MedicallyAttended_Falls_CIF", "Medically Attended Falls", df[df["t_mf"].notna()], "t_mf", "e_mf", "s_mf", True, "Cumulative Incidence (%)", 35),
    ]
    for stem, title, sub, tc, ec, sc, is_cr, ylab, ymax in cfgs:
        d3 = sub[[tc, ec, "g_hl", "g_ps", "g_both"] + COVS_15].dropna().copy()
        mod3 = su.fit_cox(d3, tc, ec, ["g_hl", "g_ps", "g_both"] + COVS_15)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        for g in [0, 1, 2, 3]:
            sg = sub[sub["exp_group"] == g]
            if is_cr:
                ts, yv = su.aalen_johansen_cif(sg[tc].to_numpy(), sg[sc].to_numpy())
            else:
                ts, yv = su.km_cumulative_incidence(sg[tc].to_numpy(), sg[ec].to_numpy())
            m7 = ts <= 7.0
            t_plot = np.append(ts[m7], 7.0)
            y_plot = np.append(yv[m7] * 100.0, yv[m7][-1] * 100.0)
            ax.step(t_plot, y_plot, where="post", color=su.PALETTE_4[g],
                    lw=(2.4 if g == 3 else 1.7), ls=("-" if g in (0, 3) else "--"), label=su.LABELS_4[g])
        ax.set_xlim(0, 7.1)
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Follow-up Time (Years)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8.0, frameon=False)
        hr_ps, lo_ps, hi_ps, pv_ps = mod3["res"]["g_ps"][:4]
        hr_b, lo_b, hi_b, pv_b = mod3["res"]["g_both"][:4]
        ax.text(
            0.25, ymax * 0.56,
            f"PS only: aHR {hr_ps:.2f} ({_p_eq(pv_ps)})\n"
            f"Both: aHR {hr_b:.2f} ({lo_b:.2f}–{hi_b:.2f})\n"
            f"          {_p_eq(pv_b)}",
            fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.92)
        )
        save_panel(fig, stem)


# ==============================================================================
# FIGURE 5: Standalone Panels 5A (ROC), 5B (Calibration), 5C (DCA), 5D (SHAP)
# ==============================================================================
def export_figure5_panels():
    print("[4/7] Exporting Figure 5A, 5B, 5C, 5D (running exact CV + XGBoost TreeSHAP)...")
    import importlib.util
    import xgboost as xgb
    import shap
    from matplotlib.patches import Patch

    spec = importlib.util.spec_from_file_location("m5", str(PROJ / "scripts" / "05_prediction_iecv_and_ml.py"))
    m5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m5)

    su.set_pub_style()
    df_main = load_charls_main()
    specs = [
        ("Model A: Clinical Base (Cox-CIF)", m5.M0_ALL, "cox", 0.0),
        ("Model B: Single-Visit (+Grip/Chair, Cox-CIF)", m5.M0_ALL + m5.M1_ADD, "cox", 0.0),
        ("Model C: +Height Loss (Elastic-Net-Cox-CIF, l1=0.5)", m5.M0_ALL + m5.M1_ADD + m5.M2_ADD, "enet_cox", 0.0),
        ("Model C: +Height Loss (XGBoost-Cox-CIF, Exploratory)", m5.M0_ALL + m5.M1_ADD + m5.M2_ADD, "xgb_cox", 0.0),
    ]
    store_main = {}
    for name, cols, mtype, rv in specs:
        store_main[name] = m5.run_cv_eval(df_main, cols, "prov_fold", model_type=mtype, bootstrap_n=20)

    m_colors = {
        "Model A: Clinical Base (Cox-CIF)": ("#7F8C8D", "--", "Model A: Clinical Base"),
        "Model B: Single-Visit (+Grip/Chair, Cox-CIF)": ("#2B5C8F", "-.", "Model B: Single-Visit (+Grip/Chair)"),
        "Model C: +Height Loss (Elastic-Net-Cox-CIF, l1=0.5)": ("#C0392B", "-", "Model C: +Height Loss (Elastic-Net-Cox)"),
        "Model C: +Height Loss (XGBoost-Cox-CIF, Exploratory)": ("#009E73", ":", "Model C: XGBoost-Cox (Exploratory)"),
    }

    # Panel 5A: 6-yr IPCW ROC
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], color="#CBD5E0", ls="--", lw=1.0)
    for k, (col, ls, short_l) in m_colors.items():
        r = store_main[k]
        fpr, tpr = m5.cr_ipcw_roc_curve(r["T"], r["S"], r["p6"], 6.0)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2.1, label=f"{short_l} (6-yr AUC = {r['AUC6']:.3f})")
    ax.set_xlabel("1 − Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title("6-Year Competing-Risk ROC (5-Fold Province CV)", loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(ls=":", alpha=0.4)
    save_panel(fig, "Figure6A_CHARLS_6yr_IPCW_ROC")

    # Panel 5B: 6-yr Competing-Risk Calibration
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 0.09], [0, 0.09], color="#718096", ls="--", lw=1.1, label="Perfect Calibration")
    for k in ["Model A: Clinical Base (Cox-CIF)", "Model B: Single-Visit (+Grip/Chair, Cox-CIF)", "Model C: +Height Loss (Elastic-Net-Cox-CIF, l1=0.5)"]:
        col, ls, short_l = m_colors[k]
        r = store_main[k]
        bins = pd.qcut(r["p6"], q=8, duplicates="drop")
        pred_m, obs_m = [], []
        for b in bins.categories:
            mask = np.asarray(bins == b)
            pred_m.append(float(np.mean(r["p6"][mask])))
            obs_m.append(m5.aj_cif_at(r["T"][mask], r["S"][mask], 6.0))
        ax.plot(pred_m, obs_m, marker="o", markersize=5.4, color=col, ls=ls, lw=1.9,
                label=f"{short_l} (Fine–Gray slope = {r['CalSlope']:.2f})")
    ax.set_xlim(0, 0.085); ax.set_ylim(0, 0.085)
    ax.set_xlabel("Predicted 6-Year Hip Fracture CIF (Cause-Specific)")
    ax.set_ylabel("Observed 6-Year Hip Fracture CIF (Aalen–Johansen)")
    ax.set_title("6-Year Competing-Risk Calibration (5-Fold Province CV)", loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(ls=":", alpha=0.4)
    save_panel(fig, "Figure6B_CHARLS_6yr_CR_Calibration")

    # Panel 5C: Competing-Risk DCA
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    pts = np.linspace(0.015, 0.065, 26)
    r0 = store_main["Model A: Clinical Base (Cox-CIF)"]
    obs_all = r0["Obs6"]
    nb_all_curve = [(obs_all - (1.0 - obs_all) * (pt / (1.0 - pt))) * 1000.0 for pt in pts]
    ax.plot(pts * 100, nb_all_curve, color="#A0AEC0", ls="--", lw=1.2, label="Refer All")
    ax.axhline(0, color="#2D3748", ls="-", lw=1.0, label="Refer None")
    for k, (col, ls, short_l) in m_colors.items():
        r = store_main[k]
        nbs = [m5.compute_dca_cr(r["T"], r["S"], r["p6"], pt) for pt in pts]
        ax.plot(pts * 100, nbs, color=col, ls=ls, lw=2.0, label=short_l)
    ax.set_xlim(1.5, 6.5)
    ax.set_ylim(-2.5, 11.0)
    ax.set_xlabel("6-Year Hip Fracture Risk Threshold for Referral (%)")
    ax.set_ylabel("Competing-Risk Net Benefit per 1,000 Screened")
    ax.set_title("Competing-Risk Decision Curve Analysis (2%–6% Range)", loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(ls=":", alpha=0.4)
    save_panel(fig, "Figure6C_CHARLS_6yr_CR_DCA")

    # Panel 5D: XGBoost-Cox TreeSHAP
    shap_cols = m5.M0_ALL + m5.M1_ADD + m5.M2_ADD
    X_sh = df_main[shap_cols].copy()
    for c in shap_cols:
        X_sh[c] = X_sh[c].fillna(X_sh[c].median())
    y_sh = np.where(df_main["e_hip"].to_numpy() == 1, df_main["t_hip"].to_numpy(), -df_main["t_hip"].to_numpy())
    rename_sh = {
        "age15": "Age (yr)", "female": "Female sex", "rural": "Rural residence",
        "bmi15": "BMI (kg/m²)", "base_ht_cm": "Baseline height (cm)", "comorb": "Chronic comorbidities",
        "arth15": "Arthritis", "prior_fall15": "Prior fall", "back_waist_pain15": "Back/waist pain",
        "poor_vision15": "Poor vision", "smoke": "Smoking", "drink": "Alcohol use",
        "grip3": "Max handgrip strength", "chair3": "5-time chair stand (s)",
        "psarc3": "Possible sarcopenia", "hl_pos": "Height loss ≥0.5 cm/yr", "both_flag": "Both (HL + PS)",
    }
    X_sh = X_sh.rename(columns=rename_sh)
    dmat = xgb.DMatrix(X_sh, label=y_sh)
    bst = xgb.train({"objective": "survival:cox", "max_depth": 2, "eta": 0.03,
                     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 15,
                     "reg_lambda": 5.0, "seed": 42, "verbosity": 0}, dmat, num_boost_round=120)
    explainer = shap.TreeExplainer(bst)
    shap_vals = explainer.shap_values(X_sh)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)[::-1][:10][::-1]
    feat_names = list(X_sh.columns)
    vals_top = mean_abs[order]
    names_top = [feat_names[i] for i in order]
    bar_cols = ["#C0392B" if np.corrcoef(X_sh.iloc[:, i], shap_vals[:, i])[0, 1] >= 0 else "#2B5C8F" for i in order]
    ax.barh(range(len(order)), vals_top, color=bar_cols, alpha=0.85, edgecolor="white")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(names_top, fontsize=9.0)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Cause-Specific Log-Hazard)")
    ax.set_title("Exploratory XGBoost–Cox Feature Importance (TreeSHAP)", loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="x", ls=":", alpha=0.4)
    ax.legend(handles=[
        Patch(facecolor="#C0392B", alpha=0.85, label="Higher value → Higher fracture hazard"),
        Patch(facecolor="#2B5C8F", alpha=0.85, label="Higher value → Lower fracture hazard"),
    ], loc="lower right", fontsize=8.2)
    save_panel(fig, "Figure6D_CHARLS_XGBoost_TreeSHAP")


# ==============================================================================
# FIGURE 6: Standalone Panels 6A (ELSA CIF), 6B (China-UK Meta Forest)
# ==============================================================================
def export_figure6_panels():
    print("[5/7] Exporting Figure 6A, 6B...")
    su.set_pub_style()
    df = pd.read_csv(ELSA_DIR / "data" / "elsa_w4_4yr_main.csv")
    with open(ELSA_DIR / "tables" / "elsa_step2_summary.json", "r", encoding="utf-8") as f:
        s2 = json.load(f)
    df["group4"] = np.where((df["hl_05"] == 1) & (df["ps_ewgsop2"] == 1), 3,
                   np.where((df["hl_05"] == 0) & (df["ps_ewgsop2"] == 1), 2,
                   np.where((df["hl_05"] == 1) & (df["ps_ewgsop2"] == 0), 1, 0)))

    # Panel 6A
    fig, ax1 = plt.subplots(figsize=(6.4, 5.2))
    cnts = {g: int((df["group4"] == g).sum()) for g in [0, 1, 2, 3]}
    short_lbl = {
        0: f"Neither (n={cnts[0]:,})",
        1: f"Height Loss Only (n={cnts[1]:,})",
        2: f"Possible Sarcopenia Only (n={cnts[2]:,})",
        3: f"Both (HL + PS; n={cnts[3]:,})",
    }
    for g in [0, 1, 2, 3]:
        sub = df[df["group4"] == g]
        ts, cifs = su.km_cumulative_incidence(sub["time_hip"].to_numpy(float), sub["ev_hip"].to_numpy(float))
        mask = ts < 11.9
        t_plot = np.append(ts[mask], 12.0)
        c_plot = np.append(100.0 * cifs[mask], 100.0 * cifs[mask][-1])
        ax1.step(t_plot, c_plot, where="post", color=su.PALETTE_4[g], lw=(2.6 if g == 3 else 1.7), label=short_lbl[g])
    w4_c = s2["w4_hip"]["both_cox"]
    w4_f = s2["w4_hip"]["both_fg"]
    ax1.set_xlim(0, 12.0)
    ax1.set_ylim(0, 14.2)
    ax1.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax1.set_xlabel("Follow-up From Exposure Completion (Years, 2008–2024)")
    ax1.set_ylabel("Cumulative Incidence of Hip Fracture (%)")
    ax1.set_title(f"UK ELSA External Validation Cohort (Age ≥60, N={len(df):,})", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.4)
    ax1.text(0.03, 0.72,
             f"Model 3 (15-covariate, Both vs Neither):\n"
             f"• Cox aHR = {w4_c[0]:.2f} ({w4_c[1]:.2f}–{w4_c[2]:.2f}), P = {su.fmt_p(w4_c[3])}\n"
             f"• Fine–Gray sHR = {w4_f[0]:.2f} ({w4_f[1]:.2f}–{w4_f[2]:.2f}), P = {su.fmt_p(w4_f[3])}\n"
             f"  (available-death competing risk)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CBD5E1", lw=0.8))
    save_panel(fig, "Figure3A_ELSA_HipFracture_CIF")

    # Panel 6B: Meta Forest
    meta = pd.read_csv(ELSA_DIR / "tables" / "TableE5_China_UK_Meta_Comparison.csv")
    def parse_ci(s):
        hr, rest = s.split(" (")
        lo, hi = rest.rstrip(")").split("–")
        return float(hr), float(lo), float(hi)
    r_hip = meta.loc[meta["Outcome / Comparison"].str.contains(r"Age ≥60 CHARLS \+ ELSA W4")].iloc[0]
    r_mrt = meta.loc[meta["Outcome / Comparison"].str.contains("All-Cause Mortality")].iloc[0]
    r_adl = meta.loc[meta["Outcome / Comparison"].str.contains("ADL Disability") & meta["Outcome / Comparison"].str.contains("ELSA W4")].iloc[0]
    r_fl  = meta.loc[meta["Outcome / Comparison"].str.contains("Injurious Falls")].iloc[0]
    ch_hip = parse_ci(r_hip["CHARLS (China) aHR"]); m_hip = parse_ci(r_hip["Pooled Random-Effects aHR (95% CI)"])
    ch_mrt = parse_ci(r_mrt["CHARLS (China) aHR"]); m_mrt = parse_ci(r_mrt["Pooled Random-Effects aHR (95% CI)"])
    ch_adl = parse_ci(r_adl["CHARLS (China) aHR"]); m_adl = parse_ci(r_adl["Pooled Random-Effects aHR (95% CI)"])
    ch_fl  = parse_ci(r_fl["CHARLS (China) aHR"]);  m_fl  = parse_ci(r_fl["Pooled Random-Effects aHR (95% CI)"])
    w4_m = s2["w4_mort_ons"]["both_cox"]
    w4_a = s2["w4_adl"]["both_cox"]
    w4_fl = s2["w4_fallinj"]["both_cox"]

    items = [
        ("Hip Fracture (Age ≥60)", ch_hip[0], ch_hip[1], ch_hip[2], "China (CHARLS)", "#2B5C8F", "o"),
        ("Hip Fracture (Age ≥60)", w4_c[0], w4_c[1], w4_c[2], "UK (ELSA W4)", "#E69F00", "s"),
        ("Hip Fracture", m_hip[0], m_hip[1], m_hip[2], "Pooled", "#C0392B", "D"),
        ("All-Cause Mortality", ch_mrt[0], ch_mrt[1], ch_mrt[2], "China (CHARLS)", "#2B5C8F", "o"),
        ("All-Cause Mortality", w4_m[0], w4_m[1], w4_m[2], "UK (ELSA ONS)", "#E69F00", "s"),
        ("All-Cause Mortality", m_mrt[0], m_mrt[1], m_mrt[2], "Pooled", "#C0392B", "D"),
        ("6-Item ADL Disability", ch_adl[0], ch_adl[1], ch_adl[2], "China (CHARLS)", "#2B5C8F", "o"),
        ("6-Item ADL Disability", w4_a[0], w4_a[1], w4_a[2], "UK (ELSA W4)", "#E69F00", "s"),
        ("6-Item ADL Disability", m_adl[0], m_adl[1], m_adl[2], "Pooled", "#C0392B", "D"),
        ("Medically Attended Falls", ch_fl[0], ch_fl[1], ch_fl[2], "China (CHARLS)", "#2B5C8F", "o"),
        ("Medically Attended Falls", w4_fl[0], w4_fl[1], w4_fl[2], "UK (ELSA W4)", "#E69F00", "s"),
        ("Injurious Falls", m_fl[0], m_fl[1], m_fl[2], "Pooled", "#C0392B", "D"),
    ]
    y_pos = [13.2, 12.2, 11.2, 9.4, 8.4, 7.4, 5.6, 4.6, 3.6, 1.8, 0.8, -0.2]
    fig, ax2 = plt.subplots(figsize=(7.6, 5.4))
    ax2.axvline(1.0, color="#64748B", ls="--", lw=1.0, zorder=1)
    for y, (out_lbl, hr, lo, hi, src, col, mk) in zip(y_pos, items):
        is_pool = (src == "Pooled")
        ax2.errorbar(hr, y, xerr=[[hr - lo], [hi - hr]], fmt=mk, color=col,
                     markersize=7.2 if is_pool else 5.8, elinewidth=2.0 if is_pool else 1.4,
                     capsize=2.8, zorder=3)
        ax2.text(4.85, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})", va="center", ha="left",
                 fontsize=8.3, fontweight="bold" if is_pool else "normal", color=col if is_pool else "#1E293B")
    for sep in [10.3, 6.5, 2.7]:
        ax2.axhline(sep, color="#E2E8F0", lw=0.8)
    ax2.set_xscale("log")
    ax2.set_xlim(0.70, 4.6)
    ax2.set_xticks([0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{src} — {out}" for out, _, _, _, src, _, _ in items], fontsize=8.4)
    ax2.set_ylim(-1.0, 14.1)
    ax2.set_xlabel("Adjusted Hazard Ratio (95% CI, Both vs Neither)")
    ax2.set_title("China (CHARLS) vs UK (ELSA) Random-Effects Meta-Analysis", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax2.text(4.85, 13.9, "aHR (95% CI)", fontsize=8.4, fontweight="bold", ha="left", color="#0F172A")
    plt.subplots_adjust(right=0.82)
    save_panel(fig, "Figure3B_China_UK_Meta_Forest")


# ==============================================================================
# FIGURE 7: Standalone Panels 7A (10-yr Stratification), 7B (6-yr Calibration)
# ==============================================================================
def export_figure7_panels():
    print("[6/7] Exporting Figure 7A, 7B (17-variable unified model)...")
    su.set_pub_style()
    with open(ELSA_DIR / "tables" / "elsa_external_cal_plotdata.json", "r", encoding="utf-8") as f:
        cal = json.load(f)
    c_cox = cal["m2_cox"]
    c_enet = cal["m2_enet"]

    # Panel 7A
    fig = plt.figure(figsize=(6.8, 5.7))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.3, 1.15], hspace=0.06)
    ax1 = fig.add_subplot(gs[0, 0])
    axRisk = fig.add_subplot(gs[1, 0], sharex=ax1)
    t_top = np.asarray(c_cox["top20_km"]["t"], dtype=float)
    y_top = np.asarray(c_cox["top20_km"]["cif"], dtype=float) * 100.0
    m_t = t_top <= 10.0
    t_top_p = np.append(t_top[m_t], 10.0); y_top_p = np.append(y_top[m_t], y_top[m_t][-1])
    t_bot = np.asarray(c_cox["bot80_km"]["t"], dtype=float)
    y_bot = np.asarray(c_cox["bot80_km"]["cif"], dtype=float) * 100.0
    m_b = t_bot <= 10.0
    t_bot_p = np.append(t_bot[m_b], 10.0); y_bot_p = np.append(y_bot[m_b], y_bot[m_b][-1])

    ax1.step(t_top_p, y_top_p, where="post", color="#C0392B", lw=2.5,
             label=f"Top 20% High-Risk (n={c_cox['top20_km']['n']:,}; 10-yr risk = {c_cox['r10_t20']:.2f}%)")
    ax1.step(t_bot_p, y_bot_p, where="post", color="#2B5C8F", lw=2.0,
             label=f"Bottom 80% Low-Risk (n={c_cox['bot80_km']['n']:,}; 10-yr risk = {c_cox['r10_b80']:.2f}%)")
    ax1.axvline(6.0, color="#94A3B8", ls=":", lw=1.0)
    ax1.text(6.14, 3.6, "6-yr calibration\nhorizon", fontsize=7.6, color="#64748B", va="center", ha="left")
    ax1.set_xlim(-0.35, 10.35)
    ax1.set_ylim(0, 12.6)
    ax1.set_ylabel("Cumulative Incidence of Hip Fracture (%)")
    ax1.set_title("External Risk Stratification in UK ELSA (Frozen CHARLS Model C)", loc="left", fontsize=10.8, fontweight="bold", pad=8)
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.1)
    ratio_10 = c_cox["r10_t20"] / c_cox["r10_b80"]
    ax1.text(
        0.03, 0.80,
        f"Frozen CHARLS ≥60 → ELSA W4 (AWGS, 17 vars):\n"
        f"• Top 20% captures {c_cox['top20_capture_pct']:.1f}% of hip fractures\n"
        f"• 10-yr risk: {c_cox['r10_t20']:.2f}% vs {c_cox['r10_b80']:.2f}% ({ratio_10:.1f}-fold)\n"
        f"• External C-index = {c_cox['c_index']:.3f} | 6-yr AUC = {c_cox['auc6_cox']:.3f}\n"
        f"• 10-yr AUC = {c_cox['auc10_cox']:.3f} (Elastic-Net C = {c_enet['c_index']:.3f})",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CBD5E1", lw=0.8)
    )
    plt.setp(ax1.get_xticklabels(), visible=False)
    rticks = [0, 2, 4, 6, 8, 10]
    axRisk.set_xlim(-0.35, 10.35)
    axRisk.set_ylim(-0.5, 1.8)
    axRisk.set_xticks(rticks)
    axRisk.set_xlabel("Follow-up From Exposure Completion in ELSA (Years)")
    axRisk.set_yticks([1, 0])
    axRisk.set_yticklabels(["Top 20%", "Bottom 80%"], fontsize=8.2)
    axRisk.tick_params(axis="y", length=0, pad=6)
    for sp in ["top", "right", "left"]:
        axRisk.spines[sp].set_visible(False)
    for xt in rticks:
        axRisk.text(xt, 1, f"{c_cox['top20_km']['at_risk'][str(xt)]:,}", ha="center", va="center", fontsize=8.0, color="#C0392B", fontweight="bold")
        axRisk.text(xt, 0, f"{c_cox['bot80_km']['at_risk'][str(xt)]:,}", ha="center", va="center", fontsize=8.0, color="#2B5C8F")
    axRisk.set_title("Number at Risk", loc="left", fontsize=8.3, fontweight="bold", pad=2)
    save_panel(fig, "Figure7A_ELSA_10yr_Risk_Stratification")

    # Panel 7B
    fig, ax2 = plt.subplots(figsize=(6.2, 5.4))
    pts_f = c_cox["frozen_6yr_cox_pts"]
    pts_u = c_cox["updated_6yr_cox_pts"]
    max_v = max(0.075, max([p["pred"] for p in pts_f + pts_u] + [p["obs"] for p in pts_f + pts_u]) * 1.15)
    ax2.plot([0, max_v], [0, max_v], ls="--", color="#64748B", lw=1.1, label="Perfect Calibration")
    ax2.plot([p["pred"] for p in pts_f], [p["obs"] for p in pts_f],
             color="#2B5C8F", marker="o", ls="-.", lw=1.9, markersize=6.2,
             label=f"Step 1: Frozen 6-yr Net-Risk Cox (O/E = {c_cox['oe6_frozen_cox']:.2f})")
    ax2.plot([p["pred"] for p in pts_u], [p["obs"] for p in pts_u],
             color="#C0392B", marker="s", ls="-", lw=2.1, markersize=6.2,
             label=f"Step 2: Baseline-Recalibrated 6-yr Cox (O/E = {c_cox['oe6_upd']:.2f}, Slope = {c_cox['cal_slope']:.2f})")
    ax2.set_xlim(0, max_v); ax2.set_ylim(0, max_v)
    ticks = np.linspace(0, round(max_v, 2), 5)
    ax2.set_xticks(ticks); ax2.set_xticklabels([f"{100*t:.1f}%" for t in ticks])
    ax2.set_yticks(ticks); ax2.set_yticklabels([f"{100*t:.1f}%" for t in ticks])
    ax2.set_xlabel("Predicted 6-Year Cause-Specific Cox Risk (%)")
    ax2.set_ylabel("Observed 6-Year KM Hip Fracture Risk in ELSA (%)")
    ax2.set_title("TRIPOD Type 3 Two-Step External Calibration (6-Year Horizon)", loc="left", fontsize=10.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.9)
    ax2.grid(ls=":", alpha=0.35)
    ax2.text(0.98, 0.03,
             f"Frozen CHARLS ≥60 → ELSA W4 (AWGS, 17 vars):\n"
             f"Cox Model C: C={c_cox['c_index']:.3f}, 6-yr AUC={c_cox['auc6_cox']:.3f}, Slope={c_cox['cal_slope']:.2f}\n"
             f"Elastic-Net C: C={c_enet['c_index']:.3f}, 6-yr AUC={c_enet['auc6_cox']:.3f}, Slope={c_enet['cal_slope']:.2f}\n"
             f"Available-death CIF: 6-yr AUC={c_cox['auc6_frozen_cif']:.3f}, CIF O/E={c_cox['oe6_frozen_cif']:.2f}",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#CBD5E1", lw=0.8))
    save_panel(fig, "Figure7B_ELSA_6yr_External_Calibration")


# ==============================================================================
# Single-panel forest plots copied into the same folder for 1-stop assembly
# ==============================================================================
def copy_single_panel_figures():
    print("[7/7] Copying single-panel code-generated forest plots (Figure 4, S1, S2)...")
    pairs = [
        (PROJ / "figures" / "Figure4_Subgroup_Forest_Plot", "Figure5_CHARLS_Subgroup_Forest"),
        (PROJ / "figures" / "FigureS1_Sensitivity_Forest_Plot", "FigureS1_CHARLS_Sensitivity_Forest"),
        (ELSA_DIR / "figures" / "FigureS2_ELSA_Sensitivity_Forest_Plot", "FigureS2_ELSA_Sensitivity_Forest"),
    ]
    for src_base, dst_stem in pairs:
        for ext in [".png", ".pdf"]:
            shutil.copy2(Path(str(src_base) + ext), OUT_DIR / f"{dst_stem}{ext}")
        print(f"  Copied {dst_stem} (.png 600 DPI + .pdf vector)")


def main():
    export_figure1_panels()
    export_figure2_panels()
    export_figure3_panels()
    export_figure5_panels()
    export_figure6_panels()
    export_figure7_panels()
    copy_single_panel_figures()
    files = sorted(OUT_DIR.glob("*"))
    print(f"\n=== ALL DONE! Exported {len(files)} files ({len(files)//2} standalone panels x PNG+PDF) to {OUT_DIR} ===")


if __name__ == "__main__":
    main()
