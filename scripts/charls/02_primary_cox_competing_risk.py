from __future__ import annotations
import os
"""Step 2: Primary Outcome Analysis — Incident Hip Fracture (2015-2023)
- Incidence rates per 1,000 person-years (with Poisson 95% CIs)
- Cox PH Models 1, 2, 3 (15 covariates) + Schoenfeld PH test
- Fine-Gray Competing Risk Model (subdistribution HR, sHR)
- Additive Interaction (RERI, AP, Synergy Index S)
- Restricted Cubic Spline (RCS) dose-response curves stratified by Possible Sarcopenia
- Generates Table 2 and Figure 2 (Aalen-Johansen CIF 0-8 yr + RCS).
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2

PROJ = Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJ / "scripts"))
import survival_utils as su

COVS_15 = [
    "age15", "female", "rural", "educ_hi", "married", "smoke", "drink",
    "bmi15", "base_ht_cm", "comorb", "arth15", "prior_fall15",
    "back_waist_pain15", "poor_vision15", "short_sleep15"
]

def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell restricted cubic spline basis for 3 knots (returns [x, s1])."""
    k1, k2, k3 = knots
    def pos_cube(v): return np.maximum(v, 0.0) ** 3
    norm = (k3 - k1) ** 2
    s1 = (pos_cube(x - k1) - pos_cube(x - k2) * (k3 - k1) / (k3 - k2) + pos_cube(x - k3) * (k2 - k1) / (k3 - k2)) / norm
    return np.column_stack([x, s1])

def main():
    su.set_pub_style()
    df = pd.read_csv(PROJ / "data" / "cohort_strict_main.csv")
    print(f"=== Step 2: Primary Hip Fracture Analysis (Strict Main Cohort N={len(df)}, HipFx={int(df['e_hip'].sum())}) ===")

    df["g_hl"] = (df["exp_group"] == 1).astype(float)
    df["g_ps"] = (df["exp_group"] == 2).astype(float)
    df["g_both"] = (df["exp_group"] == 3).astype(float)
    exp_cols = ["g_hl", "g_ps", "g_both"]

    # Fit Model 1 (Crude), Model 2 (Age+Sex), Model 3 (Full 15 Covariates), and Fine-Gray (Model 3)
    m1 = su.fit_cox(df, "t_hip", "e_hip", exp_cols)
    m2 = su.fit_cox(df, "t_hip", "e_hip", exp_cols + ["age15", "female"])
    m3 = su.fit_cox(df, "t_hip", "e_hip", exp_cols + COVS_15)
    fg3 = su.fit_fine_gray(df, "t_hip", "s_hip", exp_cols + COVS_15)

    ph_pvals = su.schoenfeld_ph_test(df, "t_hip", "e_hip", exp_cols + COVS_15, m3["beta"])
    print("  Schoenfeld PH P-values (exposure terms):", {k: round(ph_pvals[k], 4) for k in exp_cols})

    inter_cox = su.additive_interaction(m3["beta"], m3["cov"], 0, 1, 2)
    inter_fg = su.additive_interaction(fg3["beta"], fg3["cov"], 0, 1, 2)

    # Complete-case subset used in Model 3 for exact reporting
    d_m3 = df[["exp_group", "t_hip", "e_hip", "s_hip"] + exp_cols + COVS_15].dropna().copy()
    print(f"  Model 3 Complete-Case N={m3['n']}, HipFx={m3['events']}, Competing Deaths={fg3['competing']}, PY={m3['person_years']:.1f}")

    # Build Table 2
    t2_rows = []
    grp_keys = [(0, None), (1, "g_hl"), (2, "g_ps"), (3, "g_both")]
    for g, k in grp_keys:
        sub_all = df[df["exp_group"] == g]
        sub_m3 = d_m3[d_m3["exp_group"] == g]
        ev_all = int(sub_all["e_hip"].sum())
        py_all = float(sub_all["t_hip"].sum())
        ir = (ev_all / py_all) * 1000.0
        # Exact Poisson 95% CI
        ir_lo = (0.5 * chi2.ppf(0.025, 2 * ev_all) / py_all * 1000.0) if ev_all > 0 else 0.0
        ir_hi = (0.5 * chi2.ppf(0.975, 2 * (ev_all + 1)) / py_all * 1000.0)
        row = {
            "Exposure Group": su.LABELS_4[g],
            "Total N (Model 3 N)": f"{len(sub_all):,} ({len(sub_m3):,})",
            "Hip Fractures, n (Model 3 n)": f"{ev_all} ({int(sub_m3['e_hip'].sum())})",
            "Person-Years": f"{py_all:,.1f}",
            "Incidence Rate per 1,000 PY (95% CI)": f"{ir:.2f} ({ir_lo:.2f}–{ir_hi:.2f})",
        }
        if k is None:
            row["Model 1 Crude HR (95% CI)"] = "1.00 (Reference)"
            row["Model 1 P"] = ""
            row["Model 2 Age/Sex aHR (95% CI)"] = "1.00 (Reference)"
            row["Model 2 P"] = ""
            row["Model 3 Full aHR (95% CI)"] = "1.00 (Reference)"
            row["Model 3 P"] = ""
            row["Fine-Gray Model 3 sHR (95% CI)"] = "1.00 (Reference)"
            row["Fine-Gray P"] = ""
        else:
            for lbl_hr, lbl_p, mod in [
                ("Model 1 Crude HR (95% CI)", "Model 1 P", m1),
                ("Model 2 Age/Sex aHR (95% CI)", "Model 2 P", m2),
                ("Model 3 Full aHR (95% CI)", "Model 3 P", m3),
                ("Fine-Gray Model 3 sHR (95% CI)", "Fine-Gray P", fg3),
            ]:
                hr, lo, hi, pv, _, _ = mod["res"][k]
                row[lbl_hr] = su.fmt_hr(hr, lo, hi)
                row[lbl_p] = su.fmt_p(pv)
        t2_rows.append(row)

    # Append additive interaction summary rows
    for metric_lbl, cox_str, cox_p, fg_str, fg_p in [
        ("Additive Interaction: RERI (95% CI)",
         f"{inter_cox['RERI']:.2f} ({inter_cox['RERI_lo']:.2f} to {inter_cox['RERI_hi']:.2f})", su.fmt_p(inter_cox["RERI_p"]),
         f"{inter_fg['RERI']:.2f} ({inter_fg['RERI_lo']:.2f} to {inter_fg['RERI_hi']:.2f})", su.fmt_p(inter_fg["RERI_p"])),
        ("Additive Interaction: AP (95% CI)",
         f"{inter_cox['AP']*100:.1f}% ({inter_cox['AP_lo']*100:.1f}% to {inter_cox['AP_hi']*100:.1f}%)", su.fmt_p(inter_cox["AP_p"]),
         f"{inter_fg['AP']*100:.1f}% ({inter_fg['AP_lo']*100:.1f}% to {inter_fg['AP_hi']*100:.1f}%)", su.fmt_p(inter_fg["AP_p"])),
        ("Additive Interaction: Synergy Index S (95% CI)",
         f"{inter_cox['S']:.2f} ({inter_cox['S_lo']:.2f}–{inter_cox['S_hi']:.2f})" if not np.isnan(inter_cox["S"]) else "NA", "",
         f"{inter_fg['S']:.2f} ({inter_fg['S_lo']:.2f}–{inter_fg['S_hi']:.2f})" if not np.isnan(inter_fg["S"]) else "NA", ""),
    ]:
        t2_rows.append({
            "Exposure Group": metric_lbl,
            "Total N (Model 3 N)": "", "Hip Fractures, n (Model 3 n)": "",
            "Person-Years": "", "Incidence Rate per 1,000 PY (95% CI)": "",
            "Model 1 Crude HR (95% CI)": "", "Model 1 P": "",
            "Model 2 Age/Sex aHR (95% CI)": "", "Model 2 P": "",
            "Model 3 Full aHR (95% CI)": cox_str, "Model 3 P": cox_p,
            "Fine-Gray Model 3 sHR (95% CI)": fg_str, "Fine-Gray P": fg_p,
        })

    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(PROJ / "tables" / "Table2_Primary_HipFracture_Cox_FineGray.csv", index=False, encoding="utf-8-sig")
    print("\n=== Table 2 Preview ===")
    print(t2_df[["Exposure Group", "Hip Fractures, n (Model 3 n)", "Model 3 Full aHR (95% CI)", "Model 3 P", "Fine-Gray Model 3 sHR (95% CI)", "Fine-Gray P"]].to_string(index=False))

    # Save machine-readable JSON
    step2_json = {
        "m1": {k: list(m1["res"][k][:4]) for k in exp_cols},
        "m2": {k: list(m2["res"][k][:4]) for k in exp_cols},
        "m3_cox": {"n": m3["n"], "events": m3["events"], "py": m3["person_years"], **{k: list(m3["res"][k][:4]) for k in exp_cols}},
        "m3_fg": {"n": fg3["n"], "events": fg3["events"], "competing_deaths": fg3["competing"], **{k: list(fg3["res"][k][:4]) for k in exp_cols}},
        "ph_pvals_exposure": {k: float(ph_pvals[k]) for k in exp_cols},
        "additive_interaction_cox": {k: (None if pd.isna(v) else float(v)) for k, v in inter_cox.items()},
        "additive_interaction_fg": {k: (None if pd.isna(v) else float(v)) for k, v in inter_fg.items()},
    }
    (PROJ / "tables" / "step2_primary_summary.json").write_text(json.dumps(step2_json, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Figure 2: Panel A (Aalen-Johansen CIF 0-8 yr + Risk Table) & Panel B (RCS)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(12.8, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[4.2, 1.35], width_ratios=[1.15, 1.0], hspace=0.06, wspace=0.25)

    # Panel A: Aalen-Johansen CIF (truncated at 7 yr per >=10% at-risk rule; models use full follow-up)
    axA = fig.add_subplot(gs[0, 0])
    axRisk = fig.add_subplot(gs[1, 0], sharex=axA)
    for g in [0, 1, 2, 3]:
        sub = df[df["exp_group"] == g]
        ts, cifs = su.aalen_johansen_cif(sub["t_hip"].to_numpy(), sub["s_hip"].to_numpy())
        m7 = ts <= 7.0
        t_plot = np.append(ts[m7], 7.0)
        c_plot = np.append(cifs[m7] * 100.0, cifs[m7][-1] * 100.0)
        lw = 2.5 if g == 3 else 1.8
        ls = "-" if g in (0, 3) else "--"
        axA.step(t_plot, c_plot, where="post", color=su.PALETTE_4[g], lw=lw, ls=ls, label=su.LABELS_4[g])

    axA.set_xlim(-0.35, 7.25)
    axA.set_ylim(0, 9.2)
    axA.set_ylabel("Cumulative Incidence of Hip Fracture (%)")
    axA.set_title("A. Competing-Risk Cumulative Incidence (Aalen–Johansen)", loc="left", fontsize=11, fontweight="bold")
    axA.grid(axis="y", ls=":", alpha=0.4)
    axA.legend(loc="upper left", fontsize=8.3)
    hr_b, lo_b, hi_b, pv_b = m3["res"]["g_both"][:4]
    shr_b, slo_b, shi_b, spv_b = fg3["res"]["g_both"][:4]
    def _p_eq(p):
        ps = su.fmt_p(p)
        return f"P {ps}" if ps.startswith("<") else f"P = {ps}"
    axA.text(
        0.15, 5.25,
        f"Both vs. Neither (15-Covariate Adjusted):\n"
        f"• Cox aHR = {hr_b:.2f} (95% CI {lo_b:.2f}–{hi_b:.2f}), {_p_eq(pv_b)}\n"
        f"• Fine–Gray sHR = {shr_b:.2f} (95% CI {slo_b:.2f}–{shi_b:.2f}), {_p_eq(spv_b)}\n"
        f"• Additive RERI = {inter_cox['RERI']:.2f} ({_p_eq(inter_cox['RERI_p'])})",
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.95)
    )
    plt.setp(axA.get_xticklabels(), visible=False)

    # Number at risk table below Panel A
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
            axRisk.text(xt, y_pos, f"{nr:,}", ha="center", va="center", fontsize=8.0, color=su.PALETTE_4[g], fontweight=("bold" if g == 3 else "normal"))
    axRisk.set_title("Number at Risk", loc="left", fontsize=8.5, fontweight="bold", pad=2)

    # Panel B: Restricted Cubic Spline (Continuous Height Loss Rate x Possible Sarcopenia)
    axB = fig.add_subplot(gs[:, 1])
    d_rcs = df[["t_hip", "e_hip", "hl_rate_cmyr", "psarc3"] + COVS_15].dropna().copy()
    # Winsorize extreme height loss rate tails at 1st/99th percentile for stable spline display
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

    # Wald test for overall height-loss effect & nonlinearity
    # Overall: beta[0,1,3,4]=0; Nonlinear: beta[1,4]=0
    chi_nl = float(b_rcs[[1, 4]] @ np.linalg.inv(cov_rcs[np.ix_([1, 4], [1, 4])]) @ b_rcs[[1, 4]])
    p_nl = float(1.0 - chi2.cdf(chi_nl, df=2))
    chi_ov = float(b_rcs[[0, 1, 3, 4]] @ np.linalg.inv(cov_rcs[np.ix_([0, 1, 3, 4], [0, 1, 3, 4])]) @ b_rcs[[0, 1, 3, 4]])
    p_ov = float(1.0 - chi2.cdf(chi_ov, df=4))

    grid = np.linspace(-0.5, min(2.0, hi_x), 150)
    Bg = rcs_basis(grid, knots)
    B0 = rcs_basis(np.array([0.0]), knots)[0]  # Reference: 0 cm/yr & No Possible Sarcopenia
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
    axB.set_title("B. Restricted Cubic Spline Dose–Response Curve", loc="left", fontsize=11, fontweight="bold")
    axB.grid(axis="y", ls=":", alpha=0.4)
    axB.legend(loc="upper left", fontsize=8.5)
    axB.text(
        -0.44, 3.55,
        f"Reference: 0.0 cm/yr & No Sarcopenia\n"
        f"P for overall = {su.fmt_p(p_ov)}\n"
        f"P for nonlinearity = {su.fmt_p(p_nl)}",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.9)
    )

    fig.savefig(PROJ / "figures" / "Figure2_HipFracture_CIF_and_RCS.png", bbox_inches="tight", dpi=600)
    fig.savefig(PROJ / "figures" / "Figure2_HipFracture_CIF_and_RCS.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved Figure 2 (PNG 600 DPI + PDF vector).")
    print("=== Step 2 Complete! ===")

if __name__ == "__main__":
    main()
