from __future__ import annotations
import os
"""Step 3: 2011-2015 Dual Cumulative Exposure & Secondary Hard Endpoints
(Incident 6-Item ADL Disability, All-Cause Mortality, Medically Attended Falls).
Generates Table 3 and Figure 3 (3-panel 0-8 year curves).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJ / "scripts"))
import survival_utils as su

COVS_15 = [
    "age15", "female", "rural", "educ_hi", "married", "smoke", "drink",
    "bmi15", "base_ht_cm", "comorb", "arth15", "prior_fall15",
    "back_waist_pain15", "poor_vision15", "short_sleep15"
]

def main():
    su.set_pub_style()
    df = pd.read_csv(PROJ / "data" / "cohort_strict_main.csv")
    df["g_hl"] = (df["exp_group"] == 1).astype(float)
    df["g_ps"] = (df["exp_group"] == 2).astype(float)
    df["g_both"] = (df["exp_group"] == 3).astype(float)
    exp_cols = ["g_hl", "g_ps", "g_both"]

    print(f"=== Step 3: Cumulative Exposure & Secondary Outcomes (Strict Main N={len(df)}) ===")
    rows_t3 = []

    # ------------------------------------------------------------------
    # Part A: Secondary Hard Endpoints (ADL Disability, Mortality, Medically Attended Fall)
    # ------------------------------------------------------------------
    sec_specs = [
        ("Incident 6-Item ADL Disability (2015 ADL=0)", df[df["t_adl"].notna()].copy(), "t_adl", "e_adl", "s_adl", True),
        ("All-Cause Mortality (2015–2023)", df[df["t_dth"].notna()].copy(), "t_dth", "e_dth", None, False),
        ("Incident Medically Attended Fall (2015–2023)", df[df["t_mf"].notna()].copy(), "t_mf", "e_mf", "s_mf", True),
    ]
    sec_results = {}
    for title, sub, tc, ec, sc, do_fg in sec_specs:
        m1 = su.fit_cox(sub, tc, ec, exp_cols)
        m3 = su.fit_cox(sub, tc, ec, exp_cols + COVS_15)
        fg = su.fit_fine_gray(sub, tc, sc, exp_cols + COVS_15) if do_fg else None
        sec_results[title] = {"m3": m3, "fg": fg}
        print(f"\n  [{title}] (M3 N={m3['n']}, Events={m3['events']}):")
        for g, k in [(0, None), (1, "g_hl"), (2, "g_ps"), (3, "g_both")]:
            sg = sub[sub["exp_group"] == g]
            ev_g = int(sg[ec].sum())
            py_g = float(sg[tc].sum())
            ir = ev_g / py_g * 1000.0 if py_g > 0 else np.nan
            row = {
                "Section / Endpoint": title,
                "Group": su.LABELS_4[g],
                "N (Events)": f"{len(sg):,} ({ev_g:,})",
                "IR per 1,000 PY": f"{ir:.1f}",
                "Model 1 Crude HR (95% CI)": "1.00 (Ref)" if k is None else su.fmt_hr(*m1["res"][k][:3]),
                "Model 3 Full aHR (95% CI)": "1.00 (Ref)" if k is None else su.fmt_hr(*m3["res"][k][:3]),
                "Model 3 P": "" if k is None else su.fmt_p(m3["res"][k][3]),
                "Fine-Gray sHR (95% CI)": ("—" if fg is None else ("1.00 (Ref)" if k is None else su.fmt_hr(*fg["res"][k][:3]))),
                "Fine-Gray P": ("" if (fg is None or k is None) else su.fmt_p(fg["res"][k][3])),
            }
            rows_t3.append(row)
            if k:
                print(f"    {su.LABELS_4[g]:40s}: aHR={row['Model 3 Full aHR (95% CI)']} (P={row['Model 3 P']}) | FG={row['Fine-Gray sHR (95% CI)']}")

    # ------------------------------------------------------------------
    # Part B: 2011-2015 Dual Time-Weighted Cumulative Exposure -> Incident Hip Fracture
    # ------------------------------------------------------------------
    dc = df.dropna(subset=["cum_hl_cmyr", "cum_psarc_waves", "cum_grip_avg", "t_hip", "e_hip"] + COVS_15).copy()
    dc["hi_cum_hl"] = (dc["cum_hl_cmyr"] >= 4.0).astype(int)  # Equivalent to linear >=2 cm over 4 yrs (area=0.5*2*4=4 cm*yr)
    dc["pers_psarc"] = (dc["cum_psarc_waves"] >= 2).astype(int)
    dc["any_psarc"] = (dc["cum_psarc_waves"] >= 1).astype(int)

    # B1. Joint: Cum HL >= 4 cm*yr x Persistent/Repeated Possible Sarcopenia (>=2 waves in 2011-2015)
    dc["c_hl"] = ((dc["hi_cum_hl"] == 1) & (dc["pers_psarc"] == 0)).astype(float)
    dc["c_ps"] = ((dc["hi_cum_hl"] == 0) & (dc["pers_psarc"] == 1)).astype(float)
    dc["c_both"] = ((dc["hi_cum_hl"] == 1) & (dc["pers_psarc"] == 1)).astype(float)
    c_cols = ["c_hl", "c_ps", "c_both"]
    mc1 = su.fit_cox(dc, "t_hip", "e_hip", c_cols)
    mc3 = su.fit_cox(dc, "t_hip", "e_hip", c_cols + COVS_15)
    fgc = su.fit_fine_gray(dc, "t_hip", "s_hip", c_cols + COVS_15)
    print(f"\n  [2011-2015 Cumulative Exposure -> Hip Fracture] (N={mc3['n']}, Events={mc3['events']}):")
    c_labels = [
        (None, "Neither (Cum HL <4 cm·yr & <2 PosSarc waves)", (dc["hi_cum_hl"] == 0) & (dc["pers_psarc"] == 0)),
        ("c_hl", "High Cum Height Loss only (≥4 cm·yr)", dc["c_hl"] == 1),
        ("c_ps", "Repeated Possible Sarcopenia only (≥2 waves)", dc["c_ps"] == 1),
        ("c_both", "Both High Cum Height Loss & Repeated PosSarc", dc["c_both"] == 1),
    ]
    for k, lbl, mask in c_labels:
        sg = dc[mask]
        ev_g, py_g = int(sg["e_hip"].sum()), float(sg["t_hip"].sum())
        row = {
            "Section / Endpoint": "2011–2015 Cumulative Burden → Hip Fracture",
            "Group": lbl,
            "N (Events)": f"{len(sg):,} ({ev_g})",
            "IR per 1,000 PY": f"{ev_g/py_g*1000.0:.2f}",
            "Model 1 Crude HR (95% CI)": "1.00 (Ref)" if k is None else su.fmt_hr(*mc1["res"][k][:3]),
            "Model 3 Full aHR (95% CI)": "1.00 (Ref)" if k is None else su.fmt_hr(*mc3["res"][k][:3]),
            "Model 3 P": "" if k is None else su.fmt_p(mc3["res"][k][3]),
            "Fine-Gray sHR (95% CI)": "1.00 (Ref)" if k is None else su.fmt_hr(*fgc["res"][k][:3]),
            "Fine-Gray P": "" if k is None else su.fmt_p(fgc["res"][k][3]),
        }
        rows_t3.append(row)
        if k:
            print(f"    {lbl:46s}: aHR={row['Model 3 Full aHR (95% CI)']} (P={row['Model 3 P']}) | FG={row['Fine-Gray sHR (95% CI)']}")

    # B2. Continuous Cumulative Exposure (per 1-SD)
    dc["cum_hl_sd"] = (dc["cum_hl_cmyr"] - dc["cum_hl_cmyr"].mean()) / dc["cum_hl_cmyr"].std()
    dc["cum_grip_def_sd"] = -(dc["cum_grip_avg"] - dc["cum_grip_avg"].mean()) / dc["cum_grip_avg"].std()
    m_cont = su.fit_cox(dc, "t_hip", "e_hip", ["cum_hl_sd", "cum_grip_def_sd"] + COVS_15)
    fg_cont = su.fit_fine_gray(dc, "t_hip", "s_hip", ["cum_hl_sd", "cum_grip_def_sd"] + COVS_15)
    for k, lbl in [("cum_hl_sd", "Cumulative Height Loss Burden (per +1 SD cm·yr)"), ("cum_grip_def_sd", "Cumulative Grip Strength Deficit (per −1 SD kg)")]:
        rows_t3.append({
            "Section / Endpoint": "Continuous 4-Year Cumulative Exposure → Hip Fracture",
            "Group": lbl,
            "N (Events)": f"{m_cont['n']:,} ({m_cont['events']})",
            "IR per 1,000 PY": "—",
            "Model 1 Crude HR (95% CI)": "—",
            "Model 3 Full aHR (95% CI)": su.fmt_hr(*m_cont["res"][k][:3]),
            "Model 3 P": su.fmt_p(m_cont["res"][k][3]),
            "Fine-Gray sHR (95% CI)": su.fmt_hr(*fg_cont["res"][k][:3]),
            "Fine-Gray P": su.fmt_p(fg_cont["res"][k][3]),
        })
        print(f"    {lbl:46s}: aHR={su.fmt_hr(*m_cont['res'][k][:3])} (P={su.fmt_p(m_cont['res'][k][3])})")

    t3_df = pd.DataFrame(rows_t3)
    t3_df.to_csv(PROJ / "tables" / "Table3_Cumulative_Exposure_and_Secondary_Outcomes.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Figure 3: Three-Panel Secondary Hard Endpoints (0-7 yr display; full FU in models)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharex=True)
    panel_cfgs = [
        (axes[0], "A. Incident 6-Item ADL Disability", df[df["t_adl"].notna()], "t_adl", "s_adl", True, "Cumulative Incidence (%)", 58,
         sec_results["Incident 6-Item ADL Disability (2015 ADL=0)"]["m3"]),
        (axes[1], "B. All-Cause Mortality", df[df["t_dth"].notna()], "t_dth", "e_dth", False, "Cumulative Mortality (%)", 38,
         sec_results["All-Cause Mortality (2015–2023)"]["m3"]),
        (axes[2], "C. Medically Attended Falls", df[df["t_mf"].notna()], "t_mf", "s_mf", True, "Cumulative Incidence (%)", 35,
         sec_results["Incident Medically Attended Fall (2015–2023)"]["m3"]),
    ]
    for ax, title, sub, tc, sc_or_ec, is_cr, ylab, ymax, mod3 in panel_cfgs:
        for g in [0, 1, 2, 3]:
            sg = sub[sub["exp_group"] == g]
            if is_cr:
                ts, yv = su.aalen_johansen_cif(sg[tc].to_numpy(), sg[sc_or_ec].to_numpy())
            else:
                ts, yv = su.km_cumulative_incidence(sg[tc].to_numpy(), sg[sc_or_ec].to_numpy())
            m7 = ts <= 7.0
            t_plot = np.append(ts[m7], 7.0)
            y_plot = np.append(yv[m7] * 100.0, yv[m7][-1] * 100.0)
            ax.step(t_plot, y_plot, where="post", color=su.PALETTE_4[g], lw=(2.4 if g == 3 else 1.7), ls=("-" if g in (0, 3) else "--"), label=su.LABELS_4[g])
        ax.set_xlim(0, 7.1)
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Follow-up Time (Years)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.4)
        hr_ps, lo_ps, hi_ps, pv_ps = mod3["res"]["g_ps"][:4]
        hr_b, lo_b, hi_b, pv_b = mod3["res"]["g_both"][:4]
        def _p_eq(p):
            ps = su.fmt_p(p)
            return f"P {ps}" if ps.startswith("<") else f"P = {ps}"
        ax.text(
            0.25, ymax * 0.72,
            f"PS only: aHR {hr_ps:.2f} ({_p_eq(pv_ps)})\n"
            f"Both: aHR {hr_b:.2f} ({lo_b:.2f}–{hi_b:.2f})\n"
            f"          {_p_eq(pv_b)}",
            fontsize=7.9, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.92)
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), fontsize=9.0, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PROJ / "figures" / "Figure3_Secondary_Outcomes_Curves.png", bbox_inches="tight", dpi=600)
    fig.savefig(PROJ / "figures" / "Figure3_Secondary_Outcomes_Curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved Table 3 and Figure 3 (PNG 600 DPI + PDF vector).")
    print("=== Step 3 Complete! ===")

if __name__ == "__main__":
    main()
