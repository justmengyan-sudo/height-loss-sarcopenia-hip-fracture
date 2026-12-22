from __future__ import annotations
import os
"""Step 4: Subgroup Interaction Analyses, 7 Core Sensitivity Analyses
(including MICE Multiple Imputation + Rubin's Rules & Discrete-Time CLogLog),
and Exploratory Non-Causal Subgroups.
Generates Figure 4, Supplementary Table S2, Supplementary Figure S1, and Supplementary Table S3.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

PROJ = Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJ / "scripts"))
import survival_utils as su

COVS_15 = [
    "age15", "female", "rural", "educ_hi", "married", "smoke", "drink",
    "bmi15", "base_ht_cm", "comorb", "arth15", "prior_fall15",
    "back_waist_pain15", "poor_vision15", "short_sleep15"
]

def fit_cloglog(df_pp: pd.DataFrame, y_col: str, x_cols: list[str], cluster_col: str | None = None):
    """Exact Discrete-Time Complementary Log-Log GLM: P(Y=1|X) = 1 - exp(-exp(eta))
    with optional subject-ID clustered Liang-Zeger / sandwich robust variance."""
    cols = [y_col] + x_cols + ([cluster_col] if cluster_col else [])
    d = df_pp[cols].dropna().copy()
    y = d[y_col].to_numpy(dtype=float)
    X_raw = d[x_cols].to_numpy(dtype=float)
    mu, sd = X_raw.mean(axis=0), X_raw.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = np.column_stack([np.ones(len(d)), (X_raw - mu) / sd])
    p = Xs.shape[1]
    beta = np.zeros(p)
    beta[0] = math.log(-math.log(max(1e-6, 1.0 - y.mean())))

    # Newton-Raphson IRLS for exact CLogLog MLE
    for _ in range(40):
        eta = np.clip(Xs @ beta, -20, 4)
        e_eta = np.exp(eta)
        prob = np.clip(1.0 - np.exp(-e_eta), 1e-10, 1.0 - 1e-10)
        # d logL / d eta = y * e_eta * (1 - prob)/prob - (1 - y) * e_eta
        r1 = np.exp(-e_eta) / prob
        g_eta = y * e_eta * r1 - (1.0 - y) * e_eta
        # Exact negative second derivative wrt eta
        w_eta = y * (e_eta * r1) * (e_eta / prob - 1.0) + (1.0 - y) * e_eta
        w_eta = np.clip(w_eta, 1e-8, 1e6)
        grad = Xs.T @ g_eta
        H = -(Xs * w_eta[:, None]).T @ Xs
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    # Evaluate exact Hessian and score residuals at converged MLE
    eta = np.clip(Xs @ beta, -20, 4)
    e_eta = np.exp(eta)
    prob = np.clip(1.0 - np.exp(-e_eta), 1e-10, 1.0 - 1e-10)
    r1 = np.exp(-e_eta) / prob
    g_eta = y * e_eta * r1 - (1.0 - y) * e_eta
    w_eta = np.clip(y * (e_eta * r1) * (e_eta / prob - 1.0) + (1.0 - y) * e_eta, 1e-8, 1e6)
    H = -(Xs * w_eta[:, None]).T @ Xs
    inv_H = np.linalg.inv(-H)
    if cluster_col:
        U_row = Xs * g_eta[:, None]
        codes, _ = pd.factorize(d[cluster_col])
        n_cl = int(codes.max()) + 1
        U_cl = np.zeros((n_cl, p))
        np.add.at(U_cl, codes, U_row)
        dof_adj = n_cl / max(1, n_cl - 1)
        cov_s = inv_H @ (dof_adj * (U_cl.T @ U_cl)) @ inv_H
    else:
        cov_s = inv_H
    b_orig = beta[1:] / sd
    se_orig = np.sqrt(np.maximum(0.0, np.diag(cov_s)[1:])) / sd
    res = {}
    for i, c in enumerate(x_cols):
        b, se = float(b_orig[i]), float(se_orig[i])
        res[c] = (math.exp(b), math.exp(b - 1.96 * se), math.exp(b + 1.96 * se), 2.0 * su.norm_sf(b / se))
    return len(d), int(y.sum()), res

def main():
    su.set_pub_style()
    df = pd.read_csv(PROJ / "data" / "cohort_strict_main.csv")
    df_broad = pd.read_csv(PROJ / "data" / "cohort_broad_sens.csv")

    for d_ in (df, df_broad):
        d_["g_hl"] = (d_["exp_group"] == 1).astype(float)
        d_["g_ps"] = (d_["exp_group"] == 2).astype(float)
        d_["g_both"] = (d_["exp_group"] == 3).astype(float)
    df_broad["g_hl"] = (df_broad["exp_group_broad"] == 1).astype(float)
    df_broad["g_ps"] = (df_broad["exp_group_broad"] == 2).astype(float)
    df_broad["g_both"] = (df_broad["exp_group_broad"] == 3).astype(float)
    exp_cols = ["g_hl", "g_ps", "g_both"]

    print(f"=== Step 4: Subgroups & 7 Core Sensitivity Analyses (Strict Main N={len(df)}) ===")

    # ------------------------------------------------------------------
    # 1. Core Subgroup Analyses + Formal LR P for interaction
    # ------------------------------------------------------------------
    sub_specs = [
        ("BMI (2-level)", "bmi_lt24", [
            ("BMI < 24.0 kg/m² (Low/Normal)", df["bmi15"] < 24.0, COVS_15),
            ("BMI ≥ 24.0 kg/m² (Overweight/Obese)", df["bmi15"] >= 24.0, COVS_15),
        ], lambda d: (d["bmi15"] < 24.0).astype(float)),
        ("BMI (3-level, China NHC)", "bmi_3lvl", [
            ("Underweight (<18.5 kg/m²)", df["bmi15"] < 18.5, COVS_15),
            ("Normal (18.5–<24.0 kg/m²)", (df["bmi15"] >= 18.5) & (df["bmi15"] < 24.0), COVS_15),
            ("Overweight/Obese (≥24.0 kg/m²)", df["bmi15"] >= 24.0, COVS_15),
        ], None),
        ("Age (65 yr cutoff)", "age_ge65", [
            ("Age 60–64 years", df["age15"] < 65, COVS_15),
            ("Age ≥ 65 years", df["age15"] >= 65, COVS_15),
        ], lambda d: (d["age15"] >= 65).astype(float)),
        ("Age (70 yr cutoff)", "age_ge70", [
            ("Age 60–69 years", df["age15"] < 70, COVS_15),
            ("Age ≥ 70 years", df["age15"] >= 70, COVS_15),
        ], lambda d: (d["age15"] >= 70).astype(float)),
        ("Sex", "female", [
            ("Men", df["female"] == 0, [c for c in COVS_15 if c != "female"]),
            ("Women", df["female"] == 1, [c for c in COVS_15 if c != "female"]),
        ], lambda d: d["female"]),
        ("Residence", "rural", [
            ("Urban", df["rural"] == 0, [c for c in COVS_15 if c != "rural"]),
            ("Rural", df["rural"] == 1, [c for c in COVS_15 if c != "rural"]),
        ], lambda d: d["rural"]),
        ("Baseline Arthritis", "arth15", [
            ("No Arthritis", df["arth15"] == 0, [c for c in COVS_15 if c != "arth15"]),
            ("Arthritis", df["arth15"] == 1, [c for c in COVS_15 if c != "arth15"]),
        ], lambda d: d["arth15"]),
        ("Prior Fall (2015)", "prior_fall15", [
            ("No Prior Fall", df["prior_fall15"] == 0, [c for c in COVS_15 if c != "prior_fall15"]),
            ("Prior Fall", df["prior_fall15"] == 1, [c for c in COVS_15 if c != "prior_fall15"]),
        ], lambda d: d["prior_fall15"]),
    ]

    sub_rows = []
    for grp_title, mod_name, strata, mod_fn in sub_specs:
        # Formal likelihood-ratio P for interaction (testing g_both * modifier)
        p_int = np.nan
        if mod_name == "bmi_3lvl":
            dt = df.dropna(subset=exp_cols + COVS_15 + ["t_hip", "e_hip"]).copy()
            dt["_mod_u"] = (dt["bmi15"] < 18.5).astype(float)
            dt["_mod_o"] = (dt["bmi15"] >= 24.0).astype(float)
            dt["_int_u"] = dt["g_both"] * dt["_mod_u"]
            dt["_int_o"] = dt["g_both"] * dt["_mod_o"]
            m_null = su.fit_cox(dt, "t_hip", "e_hip", exp_cols + ["_mod_u", "_mod_o"] + COVS_15)
            m_full = su.fit_cox(dt, "t_hip", "e_hip", exp_cols + ["_mod_u", "_mod_o", "_int_u", "_int_o"] + COVS_15)
            lr_stat = max(0.0, 2.0 * (m_full["ll"] - m_null["ll"]))
            p_int = float(1.0 - chi2.cdf(lr_stat, df=2))
        elif mod_name is not None and mod_fn is not None:
            dt = df.dropna(subset=exp_cols + COVS_15 + ["t_hip", "e_hip"]).copy()
            dt["_mod"] = mod_fn(dt)
            dt["_int_both"] = dt["g_both"] * dt["_mod"]
            base_c = [c for c in COVS_15 if c != mod_name] + (["_mod"] if mod_name not in COVS_15 else [mod_name])
            # Wait: avoid duplicate col if mod_name in COVS_15
            if mod_name in COVS_15:
                m_null = su.fit_cox(dt, "t_hip", "e_hip", exp_cols + COVS_15)
                m_full = su.fit_cox(dt, "t_hip", "e_hip", exp_cols + ["_int_both"] + COVS_15)
            else:
                m_null = su.fit_cox(dt, "t_hip", "e_hip", exp_cols + ["_mod"] + COVS_15)
                m_full = su.fit_cox(dt, "t_hip", "e_hip", exp_cols + ["_mod", "_int_both"] + COVS_15)
            lr_stat = max(0.0, 2.0 * (m_full["ll"] - m_null["ll"]))
            p_int = float(1.0 - chi2.cdf(lr_stat, df=1))

        for idx_s, (slbl, mask, scovs) in enumerate(strata):
            sub = df[mask].copy()
            n_both = int(sub.dropna(subset=exp_cols + scovs + ["t_hip", "e_hip"])["g_both"].sum())
            ev_both = int(sub.dropna(subset=exp_cols + scovs + ["t_hip", "e_hip"]).loc[lambda x: x["g_both"] == 1, "e_hip"].sum())
            if ev_both < 2 or n_both < 15:
                hr, lo, hi, pv = np.nan, np.nan, np.nan, np.nan
                n_s, ev_s = len(sub.dropna(subset=exp_cols + scovs + ["t_hip", "e_hip"])), int(sub.dropna(subset=exp_cols + scovs + ["t_hip", "e_hip"])["e_hip"].sum())
            else:
                ms = su.fit_cox(sub, "t_hip", "e_hip", exp_cols + scovs)
                n_s, ev_s = ms["n"], ms["events"]
                hr, lo, hi, pv = ms["res"]["g_both"][:4]
            sub_rows.append({
                "Category": grp_title,
                "Subgroup": slbl,
                "N": n_s, "Total_HipFx": ev_s, "Both_N": n_both, "Both_HipFx": ev_both,
                "aHR": hr, "CI_lo": lo, "CI_hi": hi,
                "aHR (95% CI)": su.fmt_hr(hr, lo, hi) if not pd.isna(hr) else "Sparse (<2 events)",
                "P": su.fmt_p(pv),
                "P_for_interaction": su.fmt_p(p_int) if idx_s == 0 and not pd.isna(p_int) else "",
            })
            print(f"  [{grp_title:18s} | {slbl:32s}] N={n_s:4d}, Fx={ev_s:3d} (Both {ev_both}/{n_both}) | aHR={su.fmt_hr(hr,lo,hi) if not pd.isna(hr) else 'Sparse'} | P_int={su.fmt_p(p_int) if idx_s==0 else ''}")

    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(PROJ / "tables" / "Table_Subgroup_Analyses.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Figure 4: Publication-Grade Subgroup Forest Plot (All Categories incl. 3-level BMI)
    # ------------------------------------------------------------------
    plot_sub = sub_df.copy().reset_index(drop=True)
    # Prepend Overall row from strict Model 3
    m_ov = su.fit_cox(df, "t_hip", "e_hip", exp_cols + COVS_15)
    ov_row = pd.DataFrame([{
        "Category": "Overall", "Subgroup": "Overall Strict Cohort",
        "N": m_ov["n"], "Total_HipFx": m_ov["events"],
        "Both_N": int(df.dropna(subset=exp_cols + COVS_15 + ["t_hip", "e_hip"])["g_both"].sum()),
        "Both_HipFx": int(df.dropna(subset=exp_cols + COVS_15 + ["t_hip", "e_hip"]).loc[lambda x: x["g_both"] == 1, "e_hip"].sum()),
        "aHR": m_ov["res"]["g_both"][0], "CI_lo": m_ov["res"]["g_both"][1], "CI_hi": m_ov["res"]["g_both"][2],
        "aHR (95% CI)": su.fmt_hr(*m_ov["res"]["g_both"][:3]), "P": su.fmt_p(m_ov["res"]["g_both"][3]),
        "P_for_interaction": ""
    }])
    plot_sub = pd.concat([ov_row, plot_sub], ignore_index=True)

    fig, ax = plt.subplots(figsize=(13.6, 8.2))
    y_pos = np.arange(len(plot_sub))[::-1]
    ax_left, ax_bot, ax_w, ax_h = 0.50, 0.085, 0.275, 0.805
    ax.set_position([ax_left, ax_bot, ax_w, ax_h])
    ax.axvline(1.0, color="#718096", ls="--", lw=1.0, zorder=1)
    ax.axvline(m_ov["res"]["g_both"][0], color="#C0392B", ls=":", lw=1.0, alpha=0.55, zorder=1)

    # Category-level alternating shading & clean horizontal separators
    cat_order = []
    for c in plot_sub["Category"]:
        if not cat_order or cat_order[-1] != c:
            cat_order.append(c)
    cat_to_block = {c: i for i, c in enumerate(cat_order)}
    y_min_ax, y_max_ax = -0.6, len(plot_sub) - 0.4

    prev_cat = None
    for idx, r in plot_sub.iterrows():
        y = y_pos[idx]
        cat = r["Category"]
        blk = cat_to_block[cat]
        is_first_in_cat = (cat != prev_cat)
        if blk % 2 == 1:
            ax.axhspan(y - 0.5, y + 0.5, color="#F4F7FA", zorder=0)
        if is_first_in_cat and idx > 0:
            y_sep_fig = ax_bot + ax_h * (((y + 0.5) - y_min_ax) / (y_max_ax - y_min_ax))
            fig.add_artist(plt.Line2D([0.015, 0.985], [y_sep_fig, y_sep_fig], color="#E2E8F0", lw=0.75, transform=fig.transFigure))

        if not pd.isna(r["aHR"]):
            is_ov = (idx == 0)
            is_hi = ("BMI < 24" in r["Subgroup"]) or ("Normal (18.5" in r["Subgroup"])
            col = "#C0392B" if (is_ov or is_hi) else "#2B5C8F"
            ax.errorbar(r["aHR"], y, xerr=[[r["aHR"] - r["CI_lo"]], [r["CI_hi"] - r["aHR"]]],
                        fmt=("D" if is_ov else "s"), color=col, ecolor=col, elinewidth=1.55, capsize=2.8,
                        markersize=(7.0 if is_ov else 5.5), zorder=3)

        fw = "bold" if (idx == 0 or "BMI < 24" in r["Subgroup"] or "Normal (18.5" in r["Subgroup"]) else "normal"
        y_fig = ax_bot + ax_h * ((y - y_min_ax) / (y_max_ax - y_min_ax))

        if is_first_in_cat:
            cat_disp = cat.replace("65 yr cutoff", "65-yr cutoff").replace("70 yr cutoff", "70-yr cutoff")
            fig.text(0.015, y_fig, cat_disp, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#0F172A")
        fig.text(0.195, y_fig, r["Subgroup"], va="center", ha="left", fontsize=8.3, fontweight=fw, color="#1E293B")
        fig.text(0.445, y_fig, f"{int(r['Both_HipFx'])}/{int(r['Both_N'])}", va="center", ha="center", fontsize=8.2, color="#334155")
        fig.text(0.790, y_fig, r["aHR (95% CI)"], va="center", ha="left", fontsize=8.3, fontweight=fw, color=("#C0392B" if (idx > 0 and ("BMI < 24" in r["Subgroup"] or "Normal (18.5" in r["Subgroup"])) else "#0F172A"))
        p_txt = r["P_for_interaction"]
        is_p_sig = bool(p_txt) and float(p_txt.replace("<", "")) < 0.05
        fig.text(0.945, y_fig, p_txt, va="center", ha="center", fontsize=8.3, fontweight=("bold" if is_p_sig else "normal"), color=("#C0392B" if is_p_sig else "#222222"))
        prev_cat = cat

    ax.set_ylim(y_min_ax, y_max_ax)
    ax.set_xscale("log")
    ax.set_xlim(0.20, 16.5)
    ax.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    ax.set_xticklabels(["0.25", "0.50", "1.00", "2.00", "4.00", "8.00", "16.0"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Adjusted Hazard Ratio (95% CI), Both vs. Neither", fontsize=9.2)
    ax.set_yticks([])
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)

    # Header bar + clean top rule
    hdr_y = 0.912
    fig.text(0.015, hdr_y, "Category", fontsize=9.0, fontweight="bold", color="#0F172A")
    fig.text(0.195, hdr_y, "Subgroup", fontsize=9.0, fontweight="bold", color="#0F172A")
    fig.text(0.445, hdr_y, "Both (Events/N)", fontsize=9.0, fontweight="bold", ha="center", color="#0F172A")
    fig.text(ax_left + ax_w / 2, hdr_y, "Forest Plot (Log Scale)", fontsize=9.0, fontweight="bold", ha="center", color="#0F172A")
    fig.text(0.790, hdr_y, "aHR (95% CI)", fontsize=9.0, fontweight="bold", color="#0F172A")
    fig.text(0.945, hdr_y, "P interaction", fontsize=9.0, fontweight="bold", ha="center", color="#0F172A")
    fig.add_artist(plt.Line2D([0.015, 0.985], [0.896, 0.896], color="#334155", lw=1.0, transform=fig.transFigure))
    fig.suptitle("Figure 4. Subgroup Analyses (15-Covariate Adjusted Cox Models)", x=0.015, y=0.965, ha="left", fontsize=11.4, fontweight="bold")
    fig.savefig(PROJ / "figures" / "Figure4_Subgroup_Forest_Plot.png", dpi=600)
    fig.savefig(PROJ / "figures" / "Figure4_Subgroup_Forest_Plot.pdf")
    plt.close(fig)
    print("  Saved Figure 4 (with Category column & 3-level BMI).")

    # ------------------------------------------------------------------
    # 2. Seven Core Sensitivity Analyses (Table S2 & Figure S1)
    # ------------------------------------------------------------------
    sens_rows = []
    def add_sens(code, desc, mod_res, col_both="g_both", extra=""):
        hr, lo, hi, pv = mod_res["res"][col_both][:4]
        sens_rows.append({
            "Code": code, "Sensitivity Analysis": desc,
            "N": mod_res["n"], "HipFx": mod_res["events"],
            "aHR": hr, "CI_lo": lo, "CI_hi": hi,
            "Both aHR (95% CI)": su.fmt_hr(hr, lo, hi), "P": su.fmt_p(pv), "Notes": extra
        })
        print(f"  [{code:4s}] {desc:54s}: N={mod_res['n']:5d}, Fx={mod_res['events']:3d} | aHR={su.fmt_hr(hr,lo,hi)}, P={su.fmt_p(pv)}")

    # Primary reference
    add_sens("Main", "Primary Strict Model 3 (Cox, Complete Case)", m_ov)

    # S1a: Broad cohort
    add_sens("S1a", "Broad cohort (allowing missing 2011/13 hip answers)", su.fit_cox(df_broad, "t_hip", "e_hip", exp_cols + COVS_15))
    # S1b: Exclude W6 26 conflicting hip IDs & 5 year-fallback IDs
    d_s1b = df[(df["w6_hip_conflict"] == 0) & (df["w6_yr_fallback"] == 0)].copy()
    add_sens("S1b", "Excluding 26 W6 conflicting & 5 fallback IDs", su.fit_cox(d_s1b, "t_hip", "e_hip", exp_cols + COVS_15))
    # S1c: Health-only hip fractures (excluding 2020 Exit_Module)
    add_sens("S1c", "Health questionnaire hip fractures only (excluding 2020 Exit)", su.fit_cox(df, "t_hip_noexit", "e_hip_noexit", exp_cols + COVS_15))
    # S1d: Extended to full CHARLS all-age >=45 cohort (including middle-aged 45-59 yrs)
    d_all45 = pd.read_csv(PROJ / "data" / "cohort_all_age45_sens.csv")
    d_all45["g_hl"] = (d_all45["exp_group"] == 1).astype(float)
    d_all45["g_ps"] = (d_all45["exp_group"] == 2).astype(float)
    d_all45["g_both"] = (d_all45["exp_group"] == 3).astype(float)
    add_sens("S1d", "Extended to full CHARLS cohort aged ≥45 years (including 45–59)", su.fit_cox(d_all45, "t_hip", "e_hip", exp_cols + COVS_15),
             extra="Operational extension of AWGS 2019 to middle-aged adults (N=9,248 total)")

    # S2a: Extended Possible Sarcopenia (genuinely rescuing qh001s4/s6 unable-to-stand participants before exclusion!)
    d_s2a = pd.read_csv(PROJ / "data" / "cohort_strict_ext_unable.csv")
    d_s2a["g_hl"] = ((d_s2a["hl_pos"] == 1) & (d_s2a["psarc3_ext_unable"] == 0)).astype(float)
    d_s2a["g_ps"] = ((d_s2a["hl_pos"] == 0) & (d_s2a["psarc3_ext_unable"] == 1)).astype(float)
    d_s2a["g_both"] = ((d_s2a["hl_pos"] == 1) & (d_s2a["psarc3_ext_unable"] == 1)).astype(float)
    add_sens("S2a", "Extended PS definition (including unable-to-stand)", su.fit_cox(d_s2a, "t_hip", "e_hip", exp_cols + COVS_15),
             extra=f"Rescues +{len(d_s2a) - len(df)} unable-to-stand participants")

    # S2b: Equation-Estimated Low Muscle Mass + Function Surrogate (Wen ASM/Ht^2 lowest 20%)
    d_s2b = df.dropna(subset=["conf_sarc3"]).copy()
    d_s2b["g_hl"] = ((d_s2b["hl_pos"] == 1) & (d_s2b["conf_sarc3"] == 0)).astype(float)
    d_s2b["g_ps"] = ((d_s2b["hl_pos"] == 0) & (d_s2b["conf_sarc3"] == 1)).astype(float)
    d_s2b["g_both"] = ((d_s2b["hl_pos"] == 1) & (d_s2b["conf_sarc3"] == 1)).astype(float)
    add_sens("S2b", "Estimated low muscle mass + function surrogate (Wen ASM/Ht²)", su.fit_cox(d_s2b, "t_hip", "e_hip", exp_cols + COVS_15),
             extra="Anthropometric equation lowest 20% cutoff; not DXA-confirmed")

    # S2c: Low Handgrip Strength only
    d_s2c = df.dropna(subset=["low_grip3"]).copy()
    d_s2c["g_hl"] = ((d_s2c["hl_pos"] == 1) & (d_s2c["low_grip3"] == 0)).astype(float)
    d_s2c["g_ps"] = ((d_s2c["hl_pos"] == 0) & (d_s2c["low_grip3"] == 1)).astype(float)
    d_s2c["g_both"] = ((d_s2c["hl_pos"] == 1) & (d_s2c["low_grip3"] == 1)).astype(float)
    add_sens("S2c", "Low handgrip strength only (without 5-chair stand)", su.fit_cox(d_s2c, "t_hip", "e_hip", exp_cols + COVS_15))

    # S3a: Absolute height loss >= 2.0 cm & >= 3.0 cm
    for code, cut in [("S3a", 2.0), ("S3b", 3.0)]:
        d_ = df.dropna(subset=["hl_abs_cm"]).copy()
        f = (d_["hl_abs_cm"] >= cut).astype(int)
        d_["g_hl"] = ((f == 1) & (d_["psarc3"] == 0)).astype(float)
        d_["g_ps"] = ((f == 0) & (d_["psarc3"] == 1)).astype(float)
        d_["g_both"] = ((f == 1) & (d_["psarc3"] == 1)).astype(float)
        add_sens(code, f"Absolute measured height loss ≥{cut:.1f} cm", su.fit_cox(d_, "t_hip", "e_hip", exp_cols + COVS_15))

    # S3c: Strict 4-year (2011->2015) height loss >= 2.0 cm
    d_4y = df.dropna(subset=["hl_11_15_cm"]).copy()
    f = (d_4y["hl_11_15_cm"] >= 2.0).astype(int)
    d_4y["g_hl"] = ((f == 1) & (d_4y["psarc3"] == 0)).astype(float)
    d_4y["g_ps"] = ((f == 0) & (d_4y["psarc3"] == 1)).astype(float)
    d_4y["g_both"] = ((f == 1) & (d_4y["psarc3"] == 1)).astype(float)
    add_sens("S3c", "Strict 4-year (2011→2015) height loss ≥2.0 cm", su.fit_cox(d_4y, "t_hip", "e_hip", exp_cols + COVS_15))

    # S3d: Relative height loss >= 1.5%
    d_rel = df.dropna(subset=["hl_rel_pct"]).copy()
    f = (d_rel["hl_rel_pct"] >= 1.5).astype(int)
    d_rel["g_hl"] = ((f == 1) & (d_rel["psarc3"] == 0)).astype(float)
    d_rel["g_ps"] = ((f == 0) & (d_rel["psarc3"] == 1)).astype(float)
    d_rel["g_both"] = ((f == 1) & (d_rel["psarc3"] == 1)).astype(float)
    add_sens("S3d", "Relative height loss ≥1.5% of baseline height", su.fit_cox(d_rel, "t_hip", "e_hip", exp_cols + COVS_15))

    # S3e: Strict 3-wave measured heights only
    add_sens("S3e", "Participants with all 3 heights (2011+2013+2015)", su.fit_cox(df[df["n_valid_heights"] == 3], "t_hip", "e_hip", exp_cols + COVS_15))

    # S3f: Year-only interview date height slope (transparent R1-M1 sensitivity vs exact year+month)
    d_yr = df.dropna(subset=["hl_pos_yr_only", "psarc3"]).copy()
    d_yr["g_hl"] = ((d_yr["hl_pos_yr_only"] == 1) & (d_yr["psarc3"] == 0)).astype(float)
    d_yr["g_ps"] = ((d_yr["hl_pos_yr_only"] == 0) & (d_yr["psarc3"] == 1)).astype(float)
    d_yr["g_both"] = ((d_yr["hl_pos_yr_only"] == 1) & (d_yr["psarc3"] == 1)).astype(float)
    add_sens("S3f", "Interview year-only height slope (vs exact year+month)", su.fit_cox(d_yr, "t_hip", "e_hip", exp_cols + COVS_15))

    # S4: 3-year landmark analysis (reset origin to 3.0 yr, excluding Wave 4 [2018] early fractures; 2020-2023 events)
    d_lag = df[(df["hip_first_wave"] != 4) & (df["t_hip"] > 3.0)].copy()
    d_lag["t_hip_lag3"] = d_lag["t_hip"] - 3.0
    add_sens("S4", "3-year landmark: exclude 2018 early fractures (2020–2023)", su.fit_cox(d_lag, "t_hip_lag3", "e_hip", exp_cols + COVS_15))

    # S5: Additional adjustment for 2015 Blood biomarkers + CESD-10 depression
    blood_covs = ["log_crp15", "hgb15", "hba1c15", "egfr15", "cesd15"]
    add_sens("S5", "Additional adjustment: 2015 Blood (CRP/Hb/HbA1c/eGFR) + CESD", su.fit_cox(df, "t_hip", "e_hip", exp_cols + COVS_15 + blood_covs))

    # S6a: Custom Python Survival FCS/MICE following White & Royston (Stat Med 2009) specification (m=20, Rubin's rules)
    # Includes event indicator (e_hip) + Nelson-Aalen cumulative hazard H_NA(t_hip) + exposures;
    # imputes binary covariates strictly via Bayesian-bootstrap Logistic/Bernoulli draws in {0,1}
    # and continuous covariates via Bayesian-bootstrap Predictive Mean Matching (PMM, k=5 donors).
    T_all = df["t_hip"].to_numpy(dtype=float)
    E_all = df["e_hip"].to_numpy(dtype=int)
    uniq_ev = np.sort(np.unique(T_all[E_all == 1]))
    na_map, cum_na = {}, 0.0
    for ut in uniq_ev:
        ar = np.sum(T_all >= ut)
        de = np.sum((T_all == ut) & (E_all == 1))
        if ar > 0:
            cum_na += de / ar
        na_map[ut] = cum_na
    H_na = np.array([na_map[uniq_ev[idx - 1]] if (idx := np.searchsorted(uniq_ev, t, side="right")) > 0 else 0.0 for t in T_all])

    bin_covs = {"female", "rural", "educ_hi", "married", "smoke", "drink", "arth15", "prior_fall15", "back_waist_pain15", "poor_vision15"}
    aux_complete = ["e_hip", "H_na_hip", "g_hl", "g_ps", "g_both"]
    df_mi_base = df.copy()
    df_mi_base["H_na_hip"] = H_na
    miss_covs = [c for c in COVS_15 if df_mi_base[c].isna().any()]
    M_IMP = 20
    b_list, v_list = [], []
    for m_idx in range(M_IMP):
        rng = np.random.default_rng(42 + m_idx)
        d_imp = df_mi_base.copy()
        # Initialize missing values by random draw from observed empirical distribution
        miss_masks = {}
        for c in miss_covs:
            mk = d_imp[c].isna().to_numpy()
            miss_masks[c] = mk
            obs_vals = d_imp.loc[~mk, c].to_numpy()
            d_imp.loc[mk, c] = rng.choice(obs_vals, size=int(mk.sum()), replace=True)

        # 8 FCS chained-equation cycles
        for _ in range(8):
            for c in miss_covs:
                mk = miss_masks[c]
                obs_idx = np.where(~mk)[0]
                mis_idx = np.where(mk)[0]
                pred_cols = [p for p in (COVS_15 + aux_complete) if p != c]
                X_all = d_imp[pred_cols].to_numpy(dtype=float)
                sc = StandardScaler()
                X_obs = sc.fit_transform(X_all[obs_idx])
                X_mis = sc.transform(X_all[mis_idx])
                y_obs = d_imp.loc[obs_idx, c].to_numpy(dtype=float)
                # Proper Bayesian bootstrap sample of observed cases to propagate parameter uncertainty
                bb_idx = rng.integers(0, len(obs_idx), size=len(obs_idx))
                if c in bin_covs:
                    if len(np.unique(y_obs[bb_idx])) < 2:
                        p_hat = np.full(len(mis_idx), np.mean(y_obs))
                    else:
                        lr = LogisticRegression(C=1.0, max_iter=300)
                        lr.fit(X_obs[bb_idx], y_obs[bb_idx].astype(int))
                        p_hat = lr.predict_proba(X_mis)[:, 1]
                    d_imp.iloc[mis_idx, d_imp.columns.get_loc(c)] = rng.binomial(1, np.clip(p_hat, 1e-6, 1.0 - 1e-6)).astype(float)
                else:
                    rg = Ridge(alpha=1.0)
                    rg.fit(X_obs[bb_idx], y_obs[bb_idx])
                    yhat_obs = rg.predict(X_obs)
                    yhat_mis = rg.predict(X_mis)
                    # Predictive Mean Matching (k=5 nearest observed donors)
                    order_o = np.argsort(yhat_obs)
                    y_sorted = y_obs[order_o]
                    yh_sorted = yhat_obs[order_o]
                    pos = np.searchsorted(yh_sorted, yhat_mis)
                    n_o = len(y_sorted)
                    drawn = np.empty(len(mis_idx), dtype=float)
                    for j_m, p_i in enumerate(pos):
                        lo_k = max(0, min(p_i - 2, n_o - 5))
                        hi_k = min(n_o, lo_k + 5)
                        drawn[j_m] = y_sorted[rng.integers(lo_k, hi_k)]
                    d_imp.iloc[mis_idx, d_imp.columns.get_loc(c)] = drawn

        # Verify zero out-of-range binary imputations
        for bc in bin_covs:
            uvals = set(np.unique(d_imp[bc].to_numpy()))
            assert uvals.issubset({0.0, 1.0}), f"Binary covariate {bc} out of {{0,1}}: {uvals}"

        mi_fit = su.fit_cox(d_imp, "t_hip", "e_hip", exp_cols + COVS_15)
        b_list.append(mi_fit["res"]["g_both"][4])
        v_list.append(mi_fit["res"]["g_both"][5] ** 2)

    b_bar = float(np.mean(b_list))
    W_var = float(np.mean(v_list))
    B_var = float(np.var(b_list, ddof=1))
    T_var = W_var + (1.0 + 1.0 / M_IMP) * B_var
    se_rubin = math.sqrt(T_var)
    hr_m, lo_m, hi_m, pv_m = math.exp(b_bar), math.exp(b_bar - 1.96 * se_rubin), math.exp(b_bar + 1.96 * se_rubin), 2.0 * su.norm_sf(b_bar / se_rubin)
    s6a_desc = f"Survival FCS/MICE (custom Python, m={M_IMP}, all {len(df):,})"
    sens_rows.append({
        "Code": "S6a", "Sensitivity Analysis": s6a_desc,
        "N": len(df), "HipFx": int(df["e_hip"].sum()),
        "aHR": hr_m, "CI_lo": lo_m, "CI_hi": hi_m,
        "Both aHR (95% CI)": su.fmt_hr(hr_m, lo_m, hi_m), "P": su.fmt_p(pv_m), "Notes": "Includes e_hip + Nelson–Aalen H(t); logistic/PMM"
    })
    print(f"  [S6a ] {s6a_desc:54s}: N={len(df):5d}, Fx={int(df['e_hip'].sum()):3d} | aHR={su.fmt_hr(hr_m,lo_m,hi_m)}, P={su.fmt_p(pv_m)}")

    # S6b: Discrete-Time Complementary Log-Log with Subject-ID Clustered Sandwich SE
    pp_rows = []
    d_cc = df.dropna(subset=exp_cols + COVS_15 + ["t_hip"]).copy()
    id_col = "ID" if "ID" in d_cc.columns else d_cc.columns[0]
    for r in d_cc.itertuples(index=False):
        sid = getattr(r, id_col)
        # Wave 4 (2018), Wave 5 (2020 incl exit), Wave 6 (2021-2023)
        base_vals = [getattr(r, c) for c in exp_cols + COVS_15]
        # Interval 1: 2015-2018
        if not pd.isna(r.hip18):
            y1 = int(r.hip18 == 1)
            pp_rows.append([sid, y1, 1.0, 0.0, 0.0] + base_vals)
            if y1 == 1: continue
        # Interval 2: 2018-2020 (Health or 2020 Exit)
        if (not pd.isna(r.hip20)) or (r.exda015 == 1):
            y2 = int((r.hip20 == 1) or (r.exda015 == 1))
            pp_rows.append([sid, y2, 0.0, 1.0, 0.0] + base_vals)
            if y2 == 1: continue
        # Interval 3: 2020-W6
        if not pd.isna(r.hip_w6):
            y3 = int(r.hip_w6 == 1)
            pp_rows.append([sid, y3, 0.0, 0.0, 1.0] + base_vals)
    pp_df = pd.DataFrame(pp_rows, columns=["sid", "y", "w_18", "w_20", "w_w6"] + exp_cols + COVS_15)
    n_pp, ev_pp, res_cl = fit_cloglog(pp_df, "y", exp_cols + ["w_20", "w_w6"] + COVS_15, cluster_col="sid")
    hr_cl, lo_cl, hi_cl, pv_cl = res_cl["g_both"]
    sens_rows.append({
        "Code": "S6b", "Sensitivity Analysis": "Discrete-time CLogLog (ID-clustered robust SE)",
        "N": len(d_cc), "HipFx": ev_pp,
        "aHR": hr_cl, "CI_lo": lo_cl, "CI_hi": hi_cl,
        "Both aHR (95% CI)": su.fmt_hr(hr_cl, lo_cl, hi_cl), "P": su.fmt_p(pv_cl), "Notes": f"{n_pp:,} person-wave intervals; subject-ID clustered SE"
    })
    print(f"  [S6b ] {'Discrete-time CLogLog (ID-clustered SE)':54s}: N={len(d_cc):5d}, Fx={ev_pp:3d} | aHR={su.fmt_hr(hr_cl,lo_cl,hi_cl)}, P={su.fmt_p(pv_cl)}")

    # S6c: Biomarker-Weighted Cox with Exact PSU-Clustered (communityID) Lin-Wei Sandwich SE
    m_s6c = su.fit_cox(df, "t_hip", "e_hip", exp_cols + COVS_15, weights_col="weight15", cluster_col="communityID")
    n_psu_s6c = int(df.dropna(subset=exp_cols + COVS_15 + ["t_hip", "e_hip", "weight15", "communityID"])["communityID"].nunique())
    add_sens("S6c", "Biomarker-weighted Cox (PSU-clustered Lin–Wei SE)", m_s6c,
             extra=f"2015 Biomarker_weight only; {n_psu_s6c} PSUs clustered")

    # S7: TRUE Independent 2013 Landmark Cohort (Rebuilt from 2013 risk set, 2013–2023 up to 10-yr FU, zero immortal-time bias!)
    lm13 = pd.read_csv(PROJ / "data" / "cohort_2013_landmark.csv")
    COVS_13 = [
        "age13", "female", "rural13", "educ_hi", "married13", "smoke13", "drink13",
        "bmi13", "base_ht_cm", "comorb13", "arth13", "prior_fall13",
        "back_waist_pain13", "poor_vision13", "sleep_hrs13"
    ]
    lm13["g_hl"] = ((lm13["hl_pos13"] == 1) & (lm13["psarc2"] == 0)).astype(float)
    lm13["g_ps"] = ((lm13["hl_pos13"] == 0) & (lm13["psarc2"] == 1)).astype(float)
    lm13["g_both"] = ((lm13["hl_pos13"] == 1) & (lm13["psarc2"] == 1)).astype(float)
    m_s7 = su.fit_cox(lm13, "t_hip_13", "e_hip_13", exp_cols + COVS_13)
    add_sens("S7", "Independent 2013 Landmark (2013 risk set, 2013–2023 follow-up)", m_s7, extra="Rebuilt from 2013 baseline + 2015–2023 events/deaths")

    s2_df = pd.DataFrame(sens_rows)
    s2_df.to_csv(PROJ / "tables" / "TableS2_Sensitivity_Analyses.csv", index=False, encoding="utf-8-sig")

    # Figure S1: Sensitivity Forest Plot
    fig, ax = plt.subplots(figsize=(12.2, 7.6))
    ax.set_position([0.44, 0.09, 0.32, 0.80])
    y_s = np.arange(len(s2_df))[::-1]
    ax.axvline(1.0, color="#718096", ls="--", lw=1.0)
    ax.axvline(m_ov["res"]["g_both"][0], color="#C0392B", ls=":", lw=1.0, alpha=0.55)
    for idx, r in s2_df.iterrows():
        y = y_s[idx]
        if idx % 2 == 1:
            ax.axhspan(y - 0.5, y + 0.5, color="#F7FAFC", zorder=0)
        is_m = (idx == 0)
        is_sig = float(r["CI_lo"]) > 1.0
        col = "#C0392B" if is_m else ("#2B5C8F" if is_sig else "#64748B")
        ax.errorbar(r["aHR"], y, xerr=[[r["aHR"] - r["CI_lo"]], [r["CI_hi"] - r["aHR"]]],
                    fmt=("D" if is_m else "s"), color=col, ecolor=col, elinewidth=1.5, capsize=2.8, markersize=(7.0 if is_m else 5.2), zorder=3)
        y_fig = 0.09 + 0.80 * ((y - (-0.6)) / (len(s2_df) - 0.4 - (-0.6)))
        fw = "bold" if is_m else "normal"
        p_s = str(r["P"]).strip()
        p_lbl = f"P {p_s}" if p_s.startswith("<") else f"P = {p_s}"
        fig.text(0.02, y_fig, f"[{r['Code']}] {r['Sensitivity Analysis']}", va="center", ha="left", fontsize=8.1, fontweight=fw)
        fig.text(0.78, y_fig, f"{r['Both aHR (95% CI)']}  ({p_lbl})", va="center", ha="left", fontsize=8.1, fontweight=fw)

    ax.set_ylim(-0.6, len(s2_df) - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 7.2)
    ax.set_xticks([0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0])
    ax.set_xticklabels(["0.75", "1.00", "1.50", "2.00", "3.00", "5.00", "7.00"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Adjusted Hazard Ratio (95% CI), Both vs. Neither")
    ax.set_yticks([])
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    fig.suptitle(f"Supplementary Figure S1. Summary of 7 Core Sensitivity Analyses ({len(s2_df)-1} Specifications)", x=0.02, y=0.96, ha="left", fontsize=11.2, fontweight="bold")
    fig.savefig(PROJ / "figures" / "FigureS1_Sensitivity_Forest_Plot.png", dpi=600)
    fig.savefig(PROJ / "figures" / "FigureS1_Sensitivity_Forest_Plot.pdf")
    plt.close(fig)
    print("  Saved Table S2 and Figure S1.")

    # ------------------------------------------------------------------
    # 3. Exploratory Subgroups (Table S3 — Strictly Non-Causal Observational!)
    # ------------------------------------------------------------------
    exp_rows = []
    # E1: Household Sitting Toilet (2015) vs Squatting Toilet
    d_t = df.dropna(subset=["sitting_toilet15"] + exp_cols + COVS_15 + ["t_hip", "e_hip"]).copy()
    d_t["inter_sit"] = d_t["g_both"] * d_t["sitting_toilet15"]
    m_tnull = su.fit_cox(d_t, "t_hip", "e_hip", exp_cols + ["sitting_toilet15"] + COVS_15)
    m_tfull = su.fit_cox(d_t, "t_hip", "e_hip", exp_cols + ["sitting_toilet15", "inter_sit"] + COVS_15)
    p_sit_int = float(1.0 - chi2.cdf(max(0.0, 2.0 * (m_tfull["ll"] - m_tnull["ll"])), df=1))
    for val, lbl in [(0.0, "Household Squatting Toilet (2015)"), (1.0, "Household Sitting Toilet (2015)")]:
        sub = d_t[d_t["sitting_toilet15"] == val]
        ms = su.fit_cox(sub, "t_hip", "e_hip", exp_cols + COVS_15)
        hr, lo, hi, pv = ms["res"]["g_both"][:4]
        exp_rows.append({
            "Exploratory Domain (Non-Causal)": "2015 Household Toilet Type",
            "Stratum / Group": lbl,
            "N": ms["n"], "HipFx": ms["events"],
            "Both aHR (95% CI)": su.fmt_hr(hr, lo, hi), "P": su.fmt_p(pv),
            "P_interaction": su.fmt_p(p_sit_int) if val == 0.0 else "",
            "Caveat": "Cross-sectional housing feature; no intervention recorded"
        })

    # E2: 2013->2015 Possible Sarcopenia Status Change among Accelerated Height Loss (>=0.5 cm/yr)
    d_rev = df.dropna(subset=["psarc2", "psarc3"] + COVS_15 + ["t_hip", "e_hip"]).copy()
    d_rev["hl_never_ps"] = ((d_rev["hl_pos"] == 1) & (d_rev["psarc2"] == 0) & (d_rev["psarc3"] == 0)).astype(float)
    d_rev["hl_impr_ps"] = ((d_rev["hl_pos"] == 1) & (d_rev["psarc2"] == 1) & (d_rev["psarc3"] == 0)).astype(float)
    d_rev["hl_actv_ps"] = ((d_rev["hl_pos"] == 1) & (d_rev["psarc3"] == 1)).astype(float)
    d_rev["nohl_ps"] = ((d_rev["hl_pos"] == 0) & (d_rev["psarc3"] == 1)).astype(float)
    m_rev = su.fit_cox(d_rev, "t_hip", "e_hip", ["hl_never_ps", "hl_impr_ps", "nohl_ps", "hl_actv_ps"] + COVS_15)
    for k, lbl in [
        ("hl_never_ps", "HL+ & Never Possible Sarcopenia (2013 & 2015)"),
        ("hl_impr_ps", "HL+ & Improved/Reversed Status (2013 Yes → 2015 No)"),
        ("hl_actv_ps", "HL+ & Active Possible Sarcopenia (2015 Yes)"),
    ]:
        hr, lo, hi, pv = m_rev["res"][k][:4]
        ng = int((d_rev[k] == 1).sum())
        eg = int(d_rev.loc[d_rev[k] == 1, "e_hip"].sum())
        exp_rows.append({
            "Exploratory Domain (Non-Causal)": "2013→2015 Sarcopenia Status Change (vs. HL− & No Sarc)",
            "Stratum / Group": lbl,
            "N": ng, "HipFx": eg,
            "Both aHR (95% CI)": su.fmt_hr(hr, lo, hi), "P": su.fmt_p(pv),
            "P_interaction": "",
            "Caveat": "Observational state change; no rehabilitation treatment data"
        })

    pd.DataFrame(exp_rows).to_csv(PROJ / "tables" / "TableS3_Exploratory_Subgroups_NonCausal.csv", index=False, encoding="utf-8-sig")
    print("  Saved Table S3 (Exploratory Subgroups).")
    print("=== Step 4 Complete! ===")

if __name__ == "__main__":
    main()
