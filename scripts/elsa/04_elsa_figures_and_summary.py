from __future__ import annotations
from pathlib import Path
"""Step 4: Generate publication-grade ELSA external validation figures (600 DPI PNG + PDF)
dynamically from verified Step 2 & Step 3 outputs, plus compiled 7-sheet Excel workbook.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "charls"))
import survival_utils as su

ELSA_DIR = os.path.join(os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2])), "elsa_validation")
DATA_DIR = os.path.join(ELSA_DIR, "data")
TBL_DIR = os.path.join(ELSA_DIR, "tables")
FIG_DIR = os.path.join(ELSA_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def make_figure_e1():
    su.set_pub_style()
    df = pd.read_csv(os.path.join(DATA_DIR, "elsa_w4_4yr_main.csv"))
    with open(os.path.join(TBL_DIR, "elsa_step2_summary.json"), "r", encoding="utf-8") as f:
        s2 = json.load(f)

    df["group4"] = np.where((df["hl_05"] == 1) & (df["ps_ewgsop2"] == 1), 3,
                   np.where((df["hl_05"] == 0) & (df["ps_ewgsop2"] == 1), 2,
                   np.where((df["hl_05"] == 1) & (df["ps_ewgsop2"] == 0), 1, 0)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: ELSA W4 12-yr Cumulative Incidence Curves (KM 1-S, from exposure completion date)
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
        lw = 2.6 if g == 3 else 1.7
        ax1.step(t_plot, c_plot, where="post", color=su.PALETTE_4[g], lw=lw, label=short_lbl[g])

    w4_c = s2["w4_hip"]["both_cox"]
    w4_f = s2["w4_hip"]["both_fg"]
    ax1.set_xlim(0, 12.0)
    ax1.set_ylim(0, 14.2)
    ax1.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax1.set_xlabel("Follow-up From Exposure Completion (Years, 2008–2024)")
    ax1.set_ylabel("Cumulative Incidence of Hip Fracture (%)")
    ax1.set_title(f"A. UK ELSA External Validation Cohort (Age ≥60, N={len(df):,})", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.3)
    ax1.text(0.03, 0.72,
             f"Model 3 (15-covariate, Both vs Neither):\n"
             f"• Cox aHR = {w4_c[0]:.2f} ({w4_c[1]:.2f}–{w4_c[2]:.2f}), P = {su.fmt_p(w4_c[3])}\n"
             f"• Fine–Gray sHR = {w4_f[0]:.2f} ({w4_f[1]:.2f}–{w4_f[2]:.2f}), P = {su.fmt_p(w4_f[3])}\n"
             f"  (available-death competing risk)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CBD5E1", lw=0.8))

    # Panel B: Cross-National Forest Plot (dynamically from Step 2 & TableE5)
    meta = pd.read_csv(os.path.join(TBL_DIR, "TableE5_China_UK_Meta_Comparison.csv"))
    def parse_ci(s):
        hr, rest = s.split(" (")
        lo, hi = rest.rstrip(")").split("–")
        return float(hr), float(lo), float(hi)

    r_hip = meta.loc[meta["Outcome / Comparison"].str.contains("Age ≥60 CHARLS \\+ ELSA W4")].iloc[0]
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
    ax2.axvline(1.0, color="#64748B", ls="--", lw=1.0, zorder=1)
    for y, (out_lbl, hr, lo, hi, src, col, mk) in zip(y_pos, items):
        is_pool = (src == "Pooled")
        ax2.errorbar(hr, y, xerr=[[hr - lo], [hi - hr]], fmt=mk, color=col,
                     markersize=7.2 if is_pool else 5.8, elinewidth=2.0 if is_pool else 1.4,
                     capsize=2.8, zorder=3)
        ax2.text(4.85, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})", va="center", ha="left",
                 fontsize=8.2, fontweight="bold" if is_pool else "normal", color=col if is_pool else "#1E293B")

    for sep in [10.3, 6.5, 2.7]:
        ax2.axhline(sep, color="#E2E8F0", lw=0.8)

    ax2.set_xscale("log")
    ax2.set_xlim(0.70, 4.6)
    ax2.set_xticks([0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{src} — {out}" for out, _, _, _, src, _, _ in items], fontsize=8.3)
    ax2.set_ylim(-1.0, 14.1)
    ax2.set_xlabel("Adjusted Hazard Ratio (95% CI, Both vs Neither)")
    ax2.set_title("B. China (CHARLS) vs UK (ELSA) Random-Effects Meta-Analysis", loc="left", pad=8)
    ax2.text(4.85, 13.9, "aHR (95% CI)", fontsize=8.4, fontweight="bold", ha="left", color="#0F172A")

    plt.tight_layout(w_pad=2.5)
    plt.subplots_adjust(right=0.87)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"FigureE1_China_UK_CrossCohort_Validation.{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def make_figure_e2():
    """Figure 7: Dedicated TRIPOD Type 3 Cross-National External Validation (CHARLS -> ELSA)
    Panel A: 10-Year Hip Fracture Risk Stratification (Frozen Model C Top 20% vs Bottom 80%) + Number at Risk
    Panel B: Two-Step 6-Year External Calibration (Step 1 Frozen vs Step 2 Baseline-Updated)
    """
    su.set_pub_style()
    with open(os.path.join(TBL_DIR, "elsa_external_cal_plotdata.json"), "r", encoding="utf-8") as f:
        cal = json.load(f)

    c_cox = cal["m2_cox"]
    c_enet = cal["m2_enet"]

    fig = plt.figure(figsize=(13.2, 5.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[4.3, 1.15], width_ratios=[1.12, 1.0], hspace=0.06, wspace=0.28)

    # Panel A: 10-Year KM Risk Stratification (Frozen CHARLS Model C Score)
    ax1 = fig.add_subplot(gs[0, 0])
    axRisk = fig.add_subplot(gs[1, 0], sharex=ax1)

    t_top = np.asarray(c_cox["top20_km"]["t"], dtype=float)
    y_top = np.asarray(c_cox["top20_km"]["cif"], dtype=float) * 100.0
    m_t = t_top <= 10.0
    t_top_p = np.append(t_top[m_t], 10.0)
    y_top_p = np.append(y_top[m_t], y_top[m_t][-1])

    t_bot = np.asarray(c_cox["bot80_km"]["t"], dtype=float)
    y_bot = np.asarray(c_cox["bot80_km"]["cif"], dtype=float) * 100.0
    m_b = t_bot <= 10.0
    t_bot_p = np.append(t_bot[m_b], 10.0)
    y_bot_p = np.append(y_bot[m_b], y_bot[m_b][-1])

    ax1.step(t_top_p, y_top_p, where="post", color="#C0392B", lw=2.5,
             label=f"Top 20% High-Risk (n={c_cox['top20_km']['n']:,}; 10-yr risk = {c_cox['r10_t20']:.2f}%)")
    ax1.step(t_bot_p, y_bot_p, where="post", color="#2B5C8F", lw=2.0,
             label=f"Bottom 80% Low-Risk (n={c_cox['bot80_km']['n']:,}; 10-yr risk = {c_cox['r10_b80']:.2f}%)")
    ax1.axvline(6.0, color="#94A3B8", ls=":", lw=1.0)
    ax1.text(6.14, 3.6, "6-yr calibration\nhorizon", fontsize=7.5, color="#64748B", va="center", ha="left")

    ax1.set_xlim(-0.35, 10.35)
    ax1.set_ylim(0, 12.6)
    ax1.set_ylabel("Cumulative Incidence of Hip Fracture (%)")
    ax1.set_title("A. External Risk Stratification in UK ELSA (Frozen CHARLS Model C)", loc="left", fontsize=10.6, fontweight="bold", pad=8)
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.0)

    ratio_10 = c_cox["r10_t20"] / c_cox["r10_b80"]
    ax1.text(
        0.03, 0.80,
        f"Frozen CHARLS ≥60 → ELSA W4 (AWGS):\n"
        f"• Top 20% captures {c_cox['top20_capture_pct']:.1f}% of hip fractures\n"
        f"• 10-yr risk: {c_cox['r10_t20']:.2f}% vs {c_cox['r10_b80']:.2f}% ({ratio_10:.1f}-fold)\n"
        f"• External C-index = {c_cox['c_index']:.3f} | 6-yr AUC = {c_cox['auc6_cox']:.3f}\n"
        f"• 10-yr AUC = {c_cox['auc10_cox']:.3f} (Elastic-Net C = {c_enet['c_index']:.3f})",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#CBD5E1", lw=0.8)
    )
    plt.setp(ax1.get_xticklabels(), visible=False)

    # Number at Risk sub-table below Panel A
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

    # Panel B: Same-Scale Two-Step TRIPOD Type 3 External Calibration (Cause-Specific Cox 6-yr vs Observed 6-yr KM)
    ax2 = fig.add_subplot(gs[:, 1])
    pts_f = c_cox["frozen_6yr_cox_pts"]
    pts_u = c_cox["updated_6yr_cox_pts"]
    max_v = max(0.075, max([p["pred"] for p in pts_f + pts_u] + [p["obs"] for p in pts_f + pts_u]) * 1.15)
    ax2.plot([0, max_v], [0, max_v], ls="--", color="#64748B", lw=1.1, label="Perfect Calibration")

    ax2.plot([p["pred"] for p in pts_f], [p["obs"] for p in pts_f],
             color="#2B5C8F", marker="o", ls="-.", lw=1.9, markersize=6.2,
             label=f"Step 1: Frozen CHARLS 6-yr Cox (O/E = {c_cox['oe6_frozen_cox']:.2f})")

    ax2.plot([p["pred"] for p in pts_u], [p["obs"] for p in pts_u],
             color="#C0392B", marker="s", ls="-", lw=2.1, markersize=6.2,
             label=f"Step 2: Baseline-Recalibrated 6-yr Cox (O/E = {c_cox['oe6_upd']:.2f}, Slope = {c_cox['cal_slope']:.2f})")

    ax2.set_xlim(0, max_v)
    ax2.set_ylim(0, max_v)
    ticks = np.linspace(0, round(max_v, 2), 5)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{100*t:.1f}%" for t in ticks])
    ax2.set_yticks(ticks)
    ax2.set_yticklabels([f"{100*t:.1f}%" for t in ticks])
    ax2.set_xlabel("Predicted 6-Year Cause-Specific Cox Risk (%)")
    ax2.set_ylabel("Observed 6-Year KM Hip Fracture Risk in ELSA (%)")
    ax2.set_title("B. TRIPOD Type 3 Two-Step External Calibration (6-Year Horizon)", loc="left", fontsize=10.6, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax2.grid(ls=":", alpha=0.35)
    ax2.text(0.98, 0.03,
             f"Frozen CHARLS ≥60 → ELSA W4 (AWGS):\n"
             f"Cox Model C: C={c_cox['c_index']:.3f}, 6-yr AUC={c_cox['auc6_cox']:.3f}, Slope={c_cox['cal_slope']:.2f}\n"
             f"Elastic-Net C: C={c_enet['c_index']:.3f}, 6-yr AUC={c_enet['auc6_cox']:.3f}, Slope={c_enet['cal_slope']:.2f}\n"
             f"Available-death CIF: 6-yr AUC={c_cox['auc6_frozen_cif']:.3f}, O/E={c_cox['oe6_frozen_cif']:.2f}",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#CBD5E1", lw=0.8))

    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"FigureE2_TRIPOD_Type3_External_Validation.{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def make_figure_s2():
    """Supplementary Figure S2: UK ELSA 13 Sensitivity Analyses Forest Plot (E0-E12),
    visually symmetric sibling to Supplementary Figure S1 (China CHARLS 19 sensitivities).
    """
    su.set_pub_style()
    sens = pd.read_csv(os.path.join(TBL_DIR, "TableE4_ELSA_Sensitivity_Analyses.csv"))

    clean_map = {
        "E0": "Primary W4 Landmark (4-yr HL + EWGSOP2)",
        "E1": "AWGS 2019 harmonized cutoff (<28/<18 kg or 5-chair ≥12 s)",
        "E2": "Include unable-to-stand participants as positive",
        "E3": "Low handgrip strength only (<27/<16 kg)",
        "E4": "Absolute 4-yr height loss ≥2.0 cm",
        "E5": "Absolute 4-yr height loss ≥3.0 cm",
        "E6": "Relative 4-yr height loss ≥1.5% of baseline height",
        "E7": "Lag analysis: exclude first-wave (Wave 5) hip fractures",
        "E8": "Further adjusted for baseline self-reported osteoporosis",
        "E8b": "Restricted to no known baseline osteoporosis (93.2%)",
        "E9": "Survival FCS/MICE (custom Python, m=20, all 3,879)",
        "E10": "Discrete-time CLogLog (ID-clustered robust SE)",
        "E11": "Survey-weighted Cox (ELSA Wave 4 weights, Lin–Wei SE)",
        "E12": "Fixed 6.5-yr follow-up horizon matching CHARLS",
    }

    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_position([0.44, 0.11, 0.32, 0.78])
    n_s = len(sens)
    ys = np.arange(n_s)[::-1]
    ax.axvline(1.0, color="#718096", ls="--", lw=1.0)
    ax.axvline(float(sens.loc[0, "HR"]), color="#C0392B", ls=":", lw=1.0, alpha=0.55)

    for idx, row in sens.iterrows():
        y = ys[idx]
        if idx % 2 == 1:
            ax.axhspan(y - 0.5, y + 0.5, color="#F7FAFC", zorder=0)
        hr, lo, hi = float(row["HR"]), float(row["CI_Low"]), float(row["CI_High"])
        is_m = (idx == 0)
        is_sig = lo > 1.0
        col = "#C0392B" if is_m else ("#2B5C8F" if is_sig else "#64748B")
        ax.errorbar(hr, y, xerr=[[hr - lo], [hi - hr]], fmt=("D" if is_m else "s"),
                    color=col, ecolor=col, elinewidth=1.55, capsize=2.8, markersize=(7.0 if is_m else 5.2), zorder=3)
        y_fig = 0.11 + 0.78 * ((y - (-0.6)) / (n_s - 0.4 - (-0.6)))
        fw = "bold" if is_m else "normal"
        code = str(row["Code"])
        desc = clean_map.get(code, code)
        p_raw = str(row["P"]).strip()
        p_lbl = f"P {p_raw}" if p_raw.startswith("<") else f"P = {float(p_raw):.3f}"
        fig.text(0.02, y_fig, f"[{code}] {desc}", va="center", ha="left", fontsize=8.2, fontweight=fw)
        fig.text(0.78, y_fig, f"{row['Both vs Neither aHR (95% CI)']}  ({p_lbl})", va="center", ha="left", fontsize=8.2, fontweight=fw)

    ax.set_ylim(-0.6, n_s - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(0.55, 5.8)
    ax.set_xticks([0.6, 1.0, 1.5, 2.0, 3.0, 5.0])
    ax.set_xticklabels(["0.60", "1.00", "1.50", "2.00", "3.00", "5.00"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Adjusted Hazard Ratio (95% CI), Both vs. Neither")
    ax.set_yticks([])
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    fig.suptitle(f"Supplementary Figure S2. UK ELSA External Validation Sensitivity Analyses ({n_s - 1} Specifications)", x=0.02, y=0.955, ha="left", fontsize=11.2, fontweight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"FigureS2_ELSA_Sensitivity_Forest_Plot.{ext}"), dpi=600)
    plt.close(fig)


def compile_excel():
    xlsx_path = os.path.join(TBL_DIR, "ALL_ELSA_VALIDATION_TABLES_2004_2024.xlsx")
    sheets = [
        ("TableE1_W4_Baseline", "TableE1_ELSA_w4_Baseline.csv"),
        ("TableE2_Primary_Sec", "TableE2_ELSA_Primary_and_Secondary.csv"),
        ("TableE3_Subgroups", "TableE3_ELSA_Subgroups.csv"),
        ("TableE4_Sensitivity", "TableE4_ELSA_Sensitivity_Analyses.csv"),
        ("TableE5_China_UK_Meta", "TableE5_China_UK_Meta_Comparison.csv"),
        ("TableE6_Ext_Pred", "TableE6_CHARLS_to_ELSA_External_Prediction.csv"),
    ]
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sname, fname in sheets:
            df = pd.read_csv(os.path.join(TBL_DIR, fname))
            df.to_excel(writer, sheet_name=sname, index=False)
    print(f"[ELSA Step 4] Compiled Excel workbook: {xlsx_path} ({len(sheets)} sheets)")


def main():
    make_figure_e1()
    make_figure_e2()
    make_figure_s2()
    compile_excel()
    print("[ELSA Step 4] Figures and Excel completed successfully.")


if __name__ == "__main__":
    main()
