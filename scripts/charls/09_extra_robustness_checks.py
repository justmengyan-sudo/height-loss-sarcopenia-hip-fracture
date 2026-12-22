from __future__ import annotations
from pathlib import Path
"""Step 9: Targeted robustness audit addressing senior epidemiological review:
  1. Nonlinear Age 4-knot Restricted Cubic Spline (RCS) Cox sensitivity (CHARLS All, CHARLS >=60, ELSA W4)
  2. VanderWeele & Ding (2017) E-value for point estimates & lower 95% CIs (rare-outcome HR formula)
  3. Measured height test-retest ICC(2,1) & within-person OLS slope SE (CHARLS Waves 1-3 & ELSA W2/W4)
  4. Continuous interaction test (annual height-loss rate x possible sarcopenia) via LRT
  5. Exact ELSA W4 overweight/obesity (BMI >= 25) prevalence & baseline verification
"""
import json
import math
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2

BASE = os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.join(BASE, "scripts"))
import survival_utils as su


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell 4-knot restricted cubic spline basis (returns k-2 = 2 nonlinear terms beyond linear x)."""
    k = knots
    denom = (k[-1] - k[0]) ** 2
    cols = []
    for j in range(len(k) - 2):
        t1 = np.maximum(0.0, x - k[j]) ** 3
        t2 = np.maximum(0.0, x - k[-2]) ** 3 * (k[-1] - k[j]) / (k[-1] - k[-2])
        t3 = np.maximum(0.0, x - k[-1]) ** 3 * (k[-2] - k[j]) / (k[-1] - k[-2])
        cols.append((t1 - t2 + t3) / denom)
    return np.column_stack(cols)


def e_value_hr(hr: float, lo: float) -> tuple[float, float]:
    """VanderWeele & Ding (Ann Intern Med 2017) E-value for rare-outcome HR (<15% cumulative incidence)."""
    def ev(val):
        if val <= 1.0:
            return 1.0
        return float(val + math.sqrt(val * (val - 1.0)))
    return ev(hr), ev(lo)


def compute_icc_2_1(mat: np.ndarray) -> float:
    """Two-way random-effects absolute-agreement single-measure ICC(2,1)."""
    n, k = mat.shape
    grand = mat.mean()
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)
    ss_tot = np.sum((mat - grand) ** 2)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_err = ss_tot - ss_rows - ss_cols
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    icc = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    return float(icc)


def main():
    ch = pd.read_csv(os.path.join(BASE, "data", "cohort_strict_main.csv"))
    ch45 = pd.read_csv(os.path.join(BASE, "data", "cohort_all_age45_sens.csv"))
    el = pd.read_csv(os.path.join(BASE, "elsa_validation", "data", "elsa_w4_4yr_main.csv"))

    # Add dummies
    for d_ in (ch, ch45):
        d_["g_hl"] = ((d_["hl_pos"] == 1) & (d_["psarc3"] == 0)).astype(float)
        d_["g_ps"] = ((d_["hl_pos"] == 0) & (d_["psarc3"] == 1)).astype(float)
        d_["g_both"] = ((d_["hl_pos"] == 1) & (d_["psarc3"] == 1)).astype(float)

    el["g_hl"] = ((el["hl_05"] == 1) & (el["ps_ewgsop2"] == 0)).astype(float)
    el["g_ps"] = ((el["hl_05"] == 0) & (el["ps_ewgsop2"] == 1)).astype(float)
    el["g_both"] = ((el["hl_05"] == 1) & (el["ps_ewgsop2"] == 1)).astype(float)

    ch_covs = [
        "age15", "female", "rural", "educ_hi", "married", "bmi15", "base_ht_cm",
        "comorb", "arth15", "prior_fall15", "back_waist_pain15", "poor_vision15",
        "smoke", "drink", "sleep_hrs15",
    ]
    el_covs = [
        "age", "female", "rural", "educ_hi", "married", "bmi", "base_ht",
        "n_chron", "arthr", "fall_bl", "pain", "sight_poor", "smoke", "drink", "sleep_bad",
    ]

    results = {}

    # 1. Age 4-knot RCS sensitivity (knots at 5th, 35th, 65th, 95th percentiles)
    rows_tbl = []
    for label, df_in, t_col, e_col, age_col, covs in [
        ("CHARLS Primary ≥60 (Model 3 + 4-knot Age RCS)", ch, "t_hip", "e_hip", "age15", ch_covs),
        ("ELSA W4 ≥60 (Model 3 + 4-knot Age RCS)", el, "time_hip", "ev_hip", "age", el_covs),
        ("CHARLS All-Age ≥45 Sens (Model 3 + 4-knot Age RCS)", ch45, "t_hip", "e_hip", "age15", ch_covs),
    ]:
        d = df_in.dropna(subset=[t_col, e_col, "g_hl", "g_ps", "g_both"] + covs).copy()
        ks = np.quantile(d[age_col].to_numpy(float), [0.05, 0.35, 0.65, 0.95])
        sp = rcs_basis(d[age_col].to_numpy(float), ks)
        d["age_rcs1"] = sp[:, 0]
        d["age_rcs2"] = sp[:, 1]
        fit_lin = su.fit_cox(d, t_col, e_col, ["g_hl", "g_ps", "g_both"] + covs)
        fit_rcs = su.fit_cox(d, t_col, e_col, ["g_hl", "g_ps", "g_both"] + covs + ["age_rcs1", "age_rcs2"])
        lrt_nonlin = max(0.0, 2.0 * (fit_rcs["ll"] - fit_lin["ll"]))
        p_nonlin = float(chi2.sf(lrt_nonlin, df=2))
        hr, lo, hi, p, _, _ = fit_rcs["res"]["g_both"]
        hr_l, lo_l, hi_l, p_l, _, _ = fit_lin["res"]["g_both"]
        ev_pt, ev_lo = e_value_hr(hr_l, lo_l)
        results[label] = {
            "n": fit_rcs["n"], "events": fit_rcs["events"],
            "linear_age_both": [hr_l, lo_l, hi_l, p_l],
            "rcs_age_both": [hr, lo, hi, p],
            "p_age_nonlinearity": p_nonlin,
            "e_value_point": ev_pt, "e_value_ci_low": ev_lo,
        }
        rows_tbl.append({
            "Cohort / Check": label,
            "N / Events": f"{fit_rcs['n']} / {fit_rcs['events']}",
            "Linear-Age aHR (95% CI)": su.fmt_hr(hr_l, lo_l, hi_l),
            "4-Knot Age-RCS aHR (95% CI)": su.fmt_hr(hr, lo, hi),
            "RCS P": su.fmt_p(p),
            "Age Nonlinearity P": su.fmt_p(p_nonlin),
            "E-Value (Point / Lower CI)": f"{ev_pt:.2f} / {ev_lo:.2f}",
        })
        print(f"[Age RCS] {label}: Linear={su.fmt_hr(hr_l, lo_l, hi_l)} -> Age-RCS={su.fmt_hr(hr, lo, hi)} (P={su.fmt_p(p)}, AgeNL P={su.fmt_p(p_nonlin)}) | E-value={ev_pt:.2f} (CI low {ev_lo:.2f})")

    # Pooled E-value
    ev_pool_pt, ev_pool_lo = e_value_hr(2.51, 1.73)
    results["pooled_ge60_evalue"] = {"point": ev_pool_pt, "ci_low": ev_pool_lo}
    print(f"[E-Value] China-UK Pooled >=60 (2.51 [1.73-3.66]): E-value = {ev_pool_pt:.2f} (Lower CI {ev_pool_lo:.2f})")

    # 2. Height test-retest ICC(2,1) & within-person OLS slope SE
    h3 = ch[["ht1_cm", "ht2_cm", "ht3_cm"]].dropna().to_numpy(float)
    icc_ch3 = compute_icc_2_1(h3)
    # Within-person residual SD around individual linear trajectory for 3-visit CHARLS (df=1)
    # Approximate residual = h2 - 0.5*(h1 + h3) (midpoint deviation)
    mid_dev = np.abs(h3[:, 1] - 0.5 * (h3[:, 0] + h3[:, 2]))
    h_ch_2 = ch[["ht1_cm", "ht3_cm"]].dropna().to_numpy(float)
    icc_ch13 = compute_icc_2_1(h_ch_2)
    # ELSA W2->W4 raw height correlation & ICC from base_ht and (base_ht - hl_abs_cm)
    h_el = np.column_stack([el["base_ht"].to_numpy(float), (el["base_ht"] - el["hl_abs_cm"]).to_numpy(float)])
    h_el = h_el[np.isfinite(h_el).all(axis=1)]
    icc_el = compute_icc_2_1(h_el)
    results["height_measurement"] = {
        "charls_3visit_n": len(h3), "charls_3visit_icc21": icc_ch3,
        "charls_3visit_median_mid_dev_cm": float(np.median(mid_dev)),
        "charls_11_15_icc21": icc_ch13,
        "elsa_w2_w4_n": len(h_el), "elsa_w2_w4_icc21": icc_el,
        "elsa_bmi_ge25_pct": float(100.0 * (el["bmi"].dropna() >= 25.0).mean()),
    }
    print(f"[Height ICC] CHARLS 3-visit (n={len(h3)}): ICC(2,1)={icc_ch3:.4f}, median midpoint deviation={np.median(mid_dev):.2f} cm | ELSA W2-W4 (n={len(h_el)}): ICC(2,1)={icc_el:.4f}")
    print(f"[ELSA BMI] Exact BMI >= 25.0%: {results['height_measurement']['elsa_bmi_ge25_pct']:.1f}% (n_valid={el['bmi'].notna().sum()})")

    # 3. Continuous interaction: continuous annual height-loss rate (per 0.5 cm/yr) x possible sarcopenia
    for cname, df_in, t_col, e_col, hl_col, ps_col, covs in [
        ("CHARLS Primary ≥60", ch, "t_hip", "e_hip", "hl_rate_cmyr", "psarc3", ch_covs),
        ("ELSA W4 ≥60", el, "time_hip", "ev_hip", "hl_slope", "ps_ewgsop2", el_covs),
        ("CHARLS All-Age ≥45 Sens", ch45, "t_hip", "e_hip", "hl_rate_cmyr", "psarc3", ch_covs),
    ]:
        d = df_in.dropna(subset=[t_col, e_col, hl_col, ps_col] + covs).copy()
        # Scale height loss per 0.5 cm/yr (winsorize extreme measurement outliers at 1st-99th pct)
        lo_w, hi_w = np.quantile(d[hl_col], [0.01, 0.99])
        d["hl_05unit"] = np.clip(d[hl_col], lo_w, hi_w) / 0.5
        d["ix_cont"] = d["hl_05unit"] * d[ps_col]
        m_main = su.fit_cox(d, t_col, e_col, ["hl_05unit", ps_col] + covs)
        m_ix = su.fit_cox(d, t_col, e_col, ["hl_05unit", ps_col, "ix_cont"] + covs)
        lrt_ix = max(0.0, 2.0 * (m_ix["ll"] - m_main["ll"]))
        p_ix = float(chi2.sf(lrt_ix, df=1))
        # Stratified slope per 0.5 cm/yr in PS=0 vs PS=1
        d0 = d[d[ps_col] == 0]; d1 = d[d[ps_col] == 1]
        s0 = su.fit_cox(d0, t_col, e_col, ["hl_05unit"] + covs)["res"]["hl_05unit"]
        s1 = su.fit_cox(d1, t_col, e_col, ["hl_05unit"] + covs)["res"]["hl_05unit"]
        results[f"cont_ix_{cname}"] = {
            "p_interaction_lrt": p_ix,
            "slope_per_05_ps0": s0[:4], "slope_per_05_ps1": s1[:4],
        }
        print(f"[Continuous Ix] {cname}: per +0.5 cm/yr in PS=0: {su.fmt_hr(*s0[:3])} (P={su.fmt_p(s0[3])}) | in PS=1: {su.fmt_hr(*s1[:3])} (P={su.fmt_p(s1[3])}) | P_int={su.fmt_p(p_ix)}")

    pd.DataFrame(rows_tbl).to_csv(os.path.join(BASE, "tables", "TableS5_AgeRCS_and_Evalue.csv"), index=False)
    with open(os.path.join(BASE, "tables", "extra_robustness_audit.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n[Step 9] Extra robustness audit completed successfully.")


if __name__ == "__main__":
    main()
