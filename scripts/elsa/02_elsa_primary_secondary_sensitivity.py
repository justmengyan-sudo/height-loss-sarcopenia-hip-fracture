from __future__ import annotations
from pathlib import Path
"""Step 2: Complete ELSA (Waves 2-11, 2004-2024) primary, secondary, subgroup,
sensitivity (E1-E12 including White-Royston survival FCS/MICE & CLogLog),
and China-UK pooled meta-analysis.
"""
import json
import math
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "charls"))
import survival_utils as su

OUT_ROOT = os.path.join(os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2])), "elsa_validation")
DATA_DIR = os.path.join(OUT_ROOT, "data")
TBL_DIR = os.path.join(OUT_ROOT, "tables")

COVS_15 = [
    "age", "female", "rural", "educ_hi", "married", "bmi", "base_ht",
    "n_chron", "arthr", "fall_bl", "pain", "sight_poor", "smoke", "drink", "sleep_bad",
]
BIN_COVS = {"female", "rural", "educ_hi", "married", "arthr", "fall_bl", "pain", "sight_poor", "smoke", "drink", "sleep_bad"}
CONT_COVS = {"age", "bmi", "base_ht", "n_chron"}


def add_dummies(df: pd.DataFrame, hl_col: str = "hl_05", ps_col: str = "ps_ewgsop2") -> pd.DataFrame:
    d = df.copy()
    d["g_hl"] = ((d[hl_col] == 1) & (d[ps_col] == 0)).astype(float)
    d["g_ps"] = ((d[hl_col] == 0) & (d[ps_col] == 1)).astype(float)
    d["g_both"] = ((d[hl_col] == 1) & (d[ps_col] == 1)).astype(float)
    d["group4"] = np.where(d["g_both"] == 1, 3, np.where(d["g_ps"] == 1, 2, np.where(d["g_hl"] == 1, 1, 0)))
    return d


def incidence_rate_1000(ev: int, py: float) -> str:
    if py <= 0:
        return "NA"
    r = 1000.0 * ev / py
    # Exact-ish Poisson Byar/normal approximation
    if ev == 0:
        return f"0.00 (0.00–{3689.0/py:.2f})"
    lo = 1000.0 * (ev * (1.0 - 1.0 / (9.0 * ev) - 1.96 / (3.0 * math.sqrt(ev))) ** 3) / py
    hi = 1000.0 * ((ev + 1) * (1.0 - 1.0 / (9.0 * (ev + 1)) + 1.96 / (3.0 * math.sqrt(ev + 1))) ** 3) / py
    return f"{r:.2f} ({lo:.2f}–{hi:.2f})"


def white_royston_survival_fcs(df: pd.DataFrame, time_col: str, event_col: str, x_cols: list[str], m: int = 10, seed: int = 2026):
    """Exact White & Royston (Stat Med 2009) survival FCS/MICE:
    Includes event indicator + Nelson-Aalen cumulative hazard H_NA(t).
    Binary covariates -> Bayesian-bootstrap Logistic regression + Bernoulli draw strictly in {0, 1}.
    Continuous covariates -> Bayesian-bootstrap predictive mean matching (PMM, k=5).
    """
    rng = np.random.default_rng(seed)
    work = df[[time_col, event_col] + x_cols].copy().reset_index(drop=True)
    # Nelson-Aalen H_NA(t)
    t_vals = work[time_col].to_numpy(dtype=float)
    e_vals = work[event_col].to_numpy(dtype=float)
    order = np.argsort(t_vals)
    uniq_t = np.unique(t_vals[e_vals == 1])
    h_map = {}
    cum = 0.0
    for ut in uniq_t:
        at_risk = np.sum(t_vals >= ut)
        d_ev = np.sum((t_vals == ut) & (e_vals == 1))
        if at_risk > 0:
            cum += d_ev / at_risk
        h_map[ut] = cum
    h_na = np.zeros(len(work))
    for i, tv in enumerate(t_vals):
        idx = np.searchsorted(uniq_t, tv, side="right") - 1
        h_na[i] = h_map[uniq_t[idx]] if idx >= 0 else 0.0
    work["_ev_ind"] = e_vals
    work["_h_na"] = h_na

    miss_cols = [c for c in x_cols if work[c].isna().any()]
    betas = []
    vars_ = []
    for imp_i in range(m):
        cur = work.copy()
        # Initial random draw from observed
        for c in miss_cols:
            obs = cur[c].dropna().to_numpy()
            miss_mask = cur[c].isna()
            cur.loc[miss_mask, c] = rng.choice(obs, size=int(miss_mask.sum()), replace=True)
        # 5 FCS cycles
        all_preds_base = [c for c in x_cols] + ["_ev_ind", "_h_na"]
        for _ in range(5):
            for c in miss_cols:
                miss_mask = work[c].isna().to_numpy()
                obs_mask = ~miss_mask
                preds = [p for p in all_preds_base if p != c]
                X_obs = cur.loc[obs_mask, preds].to_numpy(dtype=float)
                y_obs = work.loc[obs_mask, c].to_numpy(dtype=float)
                X_mis = cur.loc[miss_mask, preds].to_numpy(dtype=float)
                mu = X_obs.mean(axis=0); sd = X_obs.std(axis=0); sd[sd == 0] = 1.0
                X_obs_s = (X_obs - mu) / sd
                X_mis_s = (X_mis - mu) / sd
                # Approximate Bayesian bootstrap
                b_idx = rng.integers(0, len(y_obs), size=len(y_obs))
                if c in BIN_COVS:
                    clf = LogisticRegression(C=10.0, max_iter=500)
                    yb = y_obs[b_idx]
                    if len(np.unique(yb)) < 2:
                        probs = np.full(len(X_mis_s), y_obs.mean())
                    else:
                        clf.fit(X_obs_s[b_idx], yb)
                        probs = clf.predict_proba(X_mis_s)[:, 1]
                    draws = (rng.random(len(probs)) < probs).astype(float)
                    assert set(np.unique(draws)).issubset({0.0, 1.0})
                    cur.loc[miss_mask, c] = draws
                else:
                    Xb = np.column_stack([np.ones(len(b_idx)), X_obs_s[b_idx]])
                    coef, *_ = np.linalg.lstsq(Xb, y_obs[b_idx], rcond=None)
                    pred_obs = np.column_stack([np.ones(len(y_obs)), X_obs_s]) @ coef
                    pred_mis = np.column_stack([np.ones(len(X_mis_s)), X_mis_s]) @ coef
                    draws = np.empty(len(pred_mis))
                    for j, pm in enumerate(pred_mis):
                        d_abs = np.abs(pred_obs - pm)
                        top5 = np.argpartition(d_abs, min(5, len(d_abs) - 1))[:5]
                        draws[j] = y_obs[rng.choice(top5)]
                    cur.loc[miss_mask, c] = draws
        fit = su.fit_cox(cur, time_col, event_col, x_cols)
        b_both = fit["res"]["g_both"][4]
        se_both = fit["res"]["g_both"][5]
        betas.append(b_both)
        vars_.append(se_both ** 2)

    # Rubin's rules
    q_bar = float(np.mean(betas))
    u_bar = float(np.mean(vars_))
    b_var = float(np.var(betas, ddof=1))
    t_var = u_bar + (1.0 + 1.0 / m) * b_var
    se_pool = math.sqrt(t_var)
    pv = 2.0 * su.norm_sf(q_bar / se_pool)
    return {
        "n": len(work), "events": int(e_vals.sum()),
        "hr": math.exp(q_bar), "lo": math.exp(q_bar - 1.96 * se_pool),
        "hi": math.exp(q_bar + 1.96 * se_pool), "p": pv,
    }


def build_baseline_table(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    rows = []
    groups = [("All", df)] + [
        (su.LABELS_4[g], df[df["group4"] == g]) for g in [0, 1, 2, 3]
    ]
    def add_cont(label, col, med=False):
        r = {"Characteristic": label}
        for gn, gdf in groups:
            s = gdf[col].dropna()
            if med:
                r[gn] = f"{s.median():.2f} ({s.quantile(0.25):.2f}–{s.quantile(0.75):.2f})"
            else:
                r[gn] = f"{s.mean():.1f} ± {s.std():.1f}"
        rows.append(r)

    def add_bin(label, col):
        r = {"Characteristic": label}
        for gn, gdf in groups:
            s = gdf[col].dropna()
            cnt = int((s == 1).sum())
            r[gn] = f"{cnt} ({100.0 * cnt / max(1, len(s)):.1f}%)"
        rows.append(r)

    rows.append({"Characteristic": "Participants, n (%)", **{gn: f"{len(gdf)} ({100.0*len(gdf)/len(df):.1f}%)" for gn, gdf in groups}})
    add_cont("Age, years, mean ± SD", "age")
    add_bin("Female sex, n (%)", "female")
    add_bin("Rural residence, n (%)", "rural")
    add_bin("Secondary/higher education, n (%)", "educ_hi")
    add_bin("Married/partnered, n (%)", "married")
    add_cont("BMI, kg/m², mean ± SD", "bmi")
    add_cont("Baseline height, cm, mean ± SD", "base_ht")
    add_cont("Annual height-loss rate, cm/yr, median (IQR)", "hl_slope", med=True)
    add_cont("Max handgrip strength, kg, mean ± SD", "grip_max")
    add_cont("5-times chair stand, s, median (IQR)", "chair_sec", med=True)
    add_cont("Chronic conditions (0–6), median (IQR)", "n_chron", med=True)
    add_bin("Arthritis, n (%)", "arthr")
    add_bin("Self-reported osteoporosis, n (%)", "osteo")
    add_bin("Prior falls at baseline, n (%)", "fall_bl")
    add_bin("Frequent pain, n (%)", "pain")
    add_bin("Poor eyesight, n (%)", "sight_poor")
    add_bin("Current smoking, n (%)", "smoke")
    add_bin("Alcohol consumption, n (%)", "drink")
    add_bin("Restless sleep, n (%)", "sleep_bad")
    rows.append({"Characteristic": "Incident hip fractures, n (%)", **{gn: f"{int(gdf['ev_hip'].sum())} ({100.0*gdf['ev_hip'].mean():.2f}%)" for gn, gdf in groups}})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TBL_DIR, f"TableE1_ELSA_{tag}_Baseline.csv"), index=False)
    return out


def run_primary_and_secondary(df_w4: pd.DataFrame):
    rows = []
    summary_json = {}

    def record_models(cohort_label, d, time_col, ev_col, cr_col, covs, outcome_name, extra_key=None):
        x_exp = ["g_hl", "g_ps", "g_both"]
        m1 = su.fit_cox(d, time_col, ev_col, x_exp)
        m2 = su.fit_cox(d, time_col, ev_col, x_exp + ["age", "female"])
        m3 = su.fit_cox(d, time_col, ev_col, x_exp + covs)
        ph = su.schoenfeld_ph_test(d, time_col, ev_col, x_exp + covs, m3["beta"])
        ai_cox = su.additive_interaction(m3["beta"], m3["cov"], 0, 1, 2)

        fg = None
        ai_fg = None
        if cr_col is not None and (d[cr_col] == 2).sum() >= 10:
            fg = su.fit_fine_gray(d, time_col, cr_col, x_exp + covs)
            ai_fg = su.additive_interaction(fg["beta"], fg["cov"], 0, 1, 2)

        for g_idx, g_key, g_name in [
            (0, None, "Neither (Ref)"),
            (1, "g_hl", "Height Loss Only"),
            (2, "g_ps", "Possible Sarcopenia Only"),
            (3, "g_both", "Both (HL + PS)"),
        ]:
            sub_g = d[d["group4"] == g_idx]
            ev_g = int(sub_g[ev_col].sum())
            py_g = float(sub_g[time_col].sum())
            if g_key is None:
                s_m1 = s_m2 = s_m3 = s_fg = "1.00 (Ref)"
                p_m3 = p_fg = ""
            else:
                s_m1 = su.fmt_hr(*m1["res"][g_key][:3])
                s_m2 = su.fmt_hr(*m2["res"][g_key][:3])
                s_m3 = su.fmt_hr(*m3["res"][g_key][:3])
                p_m3 = su.fmt_p(m3["res"][g_key][3])
                if fg is not None:
                    s_fg = su.fmt_hr(*fg["res"][g_key][:3])
                    p_fg = su.fmt_p(fg["res"][g_key][3])
                else:
                    s_fg = "NA (ONS mortality ended W6)"
                    p_fg = ""
            rows.append({
                "Cohort": cohort_label,
                "Outcome": outcome_name,
                "Exposure Group": g_name,
                "Events / N": f"{ev_g} / {len(sub_g)}",
                "IR / 1,000 PY (95% CI)": incidence_rate_1000(ev_g, py_g),
                "Model 1 Unadjusted HR": s_m1,
                "Model 2 Age+Sex aHR": s_m2,
                "Model 3 Full Cox aHR (95% CI)": s_m3,
                "Model 3 Cox P": p_m3,
                "Model 3 Complete-Case N / Events": f"{m3['n']} / {m3['events']}",
                "Fine-Gray sHR (95% CI)": s_fg,
                "Fine-Gray P": p_fg,
            })

        if extra_key:
            summary_json[extra_key] = {
                "n_all": len(d), "events_all": int(d[ev_col].sum()),
                "n_cc": m3["n"], "events_cc": m3["events"],
                "hl_cox": m3["res"]["g_hl"], "ps_cox": m3["res"]["g_ps"], "both_cox": m3["res"]["g_both"],
                "ph_p": {k: ph[k] for k in x_exp},
                "ai_cox": ai_cox,
                "both_fg": fg["res"]["g_both"] if fg else None,
                "ai_fg": ai_fg,
            }
        print(f"[{cohort_label} | {outcome_name}] M3 CC={m3['n']}/{m3['events']} | HL={su.fmt_hr(*m3['res']['g_hl'][:3])} (P={su.fmt_p(m3['res']['g_hl'][3])}) | PS={su.fmt_hr(*m3['res']['g_ps'][:3])} (P={su.fmt_p(m3['res']['g_ps'][3])}) | Both={su.fmt_hr(*m3['res']['g_both'][:3])} (P={su.fmt_p(m3['res']['g_both'][3])}) | PH_both={ph['g_both']:.3f} | RERI={ai_cox['RERI']:.2f} (P={ai_cox['RERI_p']:.3f})")
        if fg:
            print(f"    -> Fine-Gray Both={su.fmt_hr(*fg['res']['g_both'][:3])} (P={su.fmt_p(fg['res']['g_both'][3])})")
        return m3

    # 1. ELSA Primary Wave 4 Landmark (2004-2008 -> 2010-2024)
    m3_w4_hip = record_models("ELSA W4 Landmark (2004-2024, 4-yr HL)", df_w4, "time_hip", "ev_hip", "status_cr_any", COVS_15, "Incident Hip Fracture (W5-W11)", "w4_hip")
    # Secondary outcomes in W4
    df_w4_adl = df_w4[df_w4["adl6_bl"] == 0].copy()
    record_models("ELSA W4 Landmark (2004-2024, 4-yr HL)", df_w4_adl, "time_adl6", "ev_adl6", None, COVS_15, "Incident 6-Item ADL Disability (W5-W11)", "w4_adl")
    df_w4_ons = df_w4[df_w4["time_dead_ons_w6"].notna() & (df_w4["time_dead_ons_w6"] > 0)].copy()
    record_models("ELSA W4 Landmark (2008-2012 ONS)", df_w4_ons, "time_dead_ons_w6", "ev_dead_ons_w6", None, COVS_15, "All-Cause Mortality (ONS W4-W6)", "w4_mort_ons")
    record_models("ELSA W4 Landmark (2004-2024, 4-yr HL)", df_w4, "time_fallinj", "ev_fallinj", None, COVS_15, "Medically Attended Injurious Falls (W5-W11)", "w4_fallinj")

    pd.DataFrame(rows).to_csv(os.path.join(TBL_DIR, "TableE2_ELSA_Primary_and_Secondary.csv"), index=False)
    return summary_json, m3_w4_hip


def run_subgroups(df_w4: pd.DataFrame):
    rows = []
    specs = [
        ("BMI (WHO cutoff)", "bmi_lt25", [(1, "BMI < 25.0 kg/m²"), (0, "BMI ≥ 25.0 kg/m²")]),
        ("BMI (CHARLS cutoff)", "bmi_lt24", [(1, "BMI < 24.0 kg/m²"), (0, "BMI ≥ 24.0 kg/m²")]),
        ("Age Group", "age_ge75", [(0, "Age 60–74 years"), (1, "Age ≥ 75 years")]),
        ("Sex", "female", [(0, "Men"), (1, "Women")]),
        ("Residence", "rural", [(0, "Urban"), (1, "Rural")]),
        ("Arthritis", "arthr", [(0, "No Arthritis"), (1, "Arthritis")]),
        ("Prior Falls", "fall_bl", [(0, "No Prior Fall"), (1, "Prior Fall")]),
    ]
    d = df_w4.copy()
    d["bmi_lt25"] = np.where(d["bmi"].isna(), np.nan, (d["bmi"] < 25.0).astype(float))
    d["bmi_lt24"] = np.where(d["bmi"].isna(), np.nan, (d["bmi"] < 24.0).astype(float))
    d["age_ge75"] = (d["age"] >= 75.0).astype(float)

    for domain, var, levels in specs:
        # LRT interaction test
        dd = d.dropna(subset=["time_hip", "ev_hip", "g_hl", "g_ps", "g_both", var] + COVS_15).copy()
        base_cols = ["g_hl", "g_ps", "g_both"] + [c for c in COVS_15 if c != var] + [var]
        m_base = su.fit_cox(dd, "time_hip", "ev_hip", base_cols)
        dd["ix_hl"] = dd["g_hl"] * dd[var]
        dd["ix_ps"] = dd["g_ps"] * dd[var]
        dd["ix_both"] = dd["g_both"] * dd[var]
        m_int = su.fit_cox(dd, "time_hip", "ev_hip", base_cols + ["ix_hl", "ix_ps", "ix_both"])
        lrt = max(0.0, 2.0 * (m_int["ll"] - m_base["ll"]))
        # chi2 df=3 survival function via scipy
        from scipy.stats import chi2
        p_int = float(chi2.sf(lrt, df=3))

        for lv, lv_lbl in levels:
            sub = d[d[var] == lv].copy()
            cov_use = [c for c in COVS_15 if c != var and sub[c].nunique(dropna=True) > 1]
            both_ev = int(sub.loc[sub["g_both"] == 1, "ev_hip"].sum())
            both_n = int((sub["g_both"] == 1).sum())
            if both_ev >= 2 and sub["ev_hip"].sum() >= 10:
                fit = su.fit_cox(sub, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + cov_use)
                hr, lo, hi, pv, _, _ = fit["res"]["g_both"]
                hr_s = su.fmt_hr(hr, lo, hi)
                p_s = su.fmt_p(pv)
                n_cc, ev_cc = fit["n"], fit["events"]
            else:
                hr_s = "Insufficient events"; p_s = "NA"; n_cc = len(sub); ev_cc = int(sub["ev_hip"].sum())
            rows.append({
                "Subgroup Domain": domain,
                "Stratum": lv_lbl,
                "Complete-Case N": n_cc,
                "Total Hip Fx": ev_cc,
                "Both Group Fx / N": f"{both_ev} / {both_n}",
                "Both vs Neither aHR (95% CI)": hr_s,
                "P": p_s,
                "P for interaction": su.fmt_p(p_int) if lv == levels[0][0] else "",
            })
            print(f"  [ELSA Subgroup] {lv_lbl:22s}: N={n_cc:4d}, Fx={ev_cc:3d}, Both={both_ev}/{both_n:3d} -> aHR={hr_s} (P={p_s}) | P_int={su.fmt_p(p_int)}")
    pd.DataFrame(rows).to_csv(os.path.join(TBL_DIR, "TableE3_ELSA_Subgroups.csv"), index=False)


def run_sensitivity_analyses(df_w4: pd.DataFrame, df_w4_ext: pd.DataFrame, panel_w4: pd.DataFrame):
    rows = []

    def add_sens(code, desc, fit_dict, hr_lo_hi_p=None):
        if hr_lo_hi_p is None:
            hr, lo, hi, p, _, _ = fit_dict["res"]["g_both"]
            n_u, ev_u = fit_dict["n"], fit_dict["events"]
        else:
            hr, lo, hi, p, n_u, ev_u = hr_lo_hi_p
        rows.append({
            "Code": code,
            "Sensitivity Analysis (ELSA External Validation)": desc,
            "N": n_u,
            "Hip Fx": ev_u,
            "Both vs Neither aHR (95% CI)": su.fmt_hr(hr, lo, hi),
            "HR": round(hr, 3), "CI_Low": round(lo, 3), "CI_High": round(hi, 3),
            "P": su.fmt_p(p),
        })
        print(f"  [{code}] {desc}: N={n_u}, Fx={ev_u} -> aHR={su.fmt_hr(hr, lo, hi)} (P={su.fmt_p(p)})")

    print("\n=== ELSA Sensitivity Analyses (E1-E12) ===")
    # E0 Primary W4
    add_sens("E0", "Primary ELSA W4 Landmark (4-yr HL >=0.5 cm/yr + EWGSOP2, W5-W11)", su.fit_cox(df_w4, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E1 AWGS 2019 harmonized cutoff
    d1 = add_dummies(df_w4, "hl_05", "ps_awgs")
    add_sens("E1", "AWGS 2019 harmonized cutoff (<28/<18 kg or 5-chair >=12 s)", su.fit_cox(d1, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E2 Rescued unable-to-stand
    d2 = add_dummies(df_w4_ext, "hl_05", "ps_ewgsop2_unable")
    add_sens("E2", "Include unable-to-complete chair stand as positive (EWGSOP2)", su.fit_cox(d2, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E3 Grip strength only
    d3 = add_dummies(df_w4.dropna(subset=["ps_grip_only"]), "hl_05", "ps_grip_only")
    add_sens("E3", "Low handgrip strength only (<27/<16 kg)", su.fit_cox(d3, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E4 Absolute height loss >= 2.0 cm
    d4 = df_w4.copy(); d4["hl2"] = (d4["hl_abs_cm"] >= 2.0).astype(int)
    d4 = add_dummies(d4, "hl2", "ps_ewgsop2")
    add_sens("E4", "Absolute 4-year height loss >=2.0 cm", su.fit_cox(d4, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E5 Absolute height loss >= 3.0 cm
    d5 = df_w4.copy(); d5["hl3"] = (d5["hl_abs_cm"] >= 3.0).astype(int)
    d5 = add_dummies(d5, "hl3", "ps_ewgsop2")
    add_sens("E5", "Absolute 4-year height loss >=3.0 cm (severe dose gradient)", su.fit_cox(d5, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E6 Relative height loss >= 1.5%
    d6 = df_w4.copy(); d6["hlr"] = (d6["hl_rel_pct"] >= 1.5).astype(int)
    d6 = add_dummies(d6, "hlr", "ps_ewgsop2")
    add_sens("E6", "Relative 4-year height loss >=1.5% of baseline height", su.fit_cox(d6, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E7 Exclude first follow-up wave (Wave 5) early hip fractures
    d7 = df_w4[df_w4["first_fx_wave"] != 5].copy()
    add_sens("E7", "Excluding early hip fractures at first follow-up wave (Wave 5)", su.fit_cox(d7, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E8 Additionally adjusted for baseline diagnosed osteoporosis!
    add_sens("E8", "Further adjusted for baseline self-reported osteoporosis", su.fit_cox(df_w4, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15 + ["osteo"]))

    # E8b Restrict to participants WITHOUT baseline self-reported osteoporosis (undiagnosed screening target)
    d8b = df_w4[df_w4["osteo"] == 0].copy()
    add_sens("E8b", "Restricted to no baseline self-reported osteoporosis (93.2%)", su.fit_cox(d8b, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15))

    # E9 Survival FCS/MICE multiple imputation (custom Python following White-Royston specification, m=20)
    mi = white_royston_survival_fcs(df_w4, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15, m=20, seed=2026)
    add_sens("E9", "Survival FCS/MICE multiple imputation (custom Python, m=20, full N)", None, (mi["hr"], mi["lo"], mi["hi"], mi["p"], mi["n"], mi["events"]))

    # E10 Discrete-time interval-censored CLogLog on W5-W11 wave panel (exact MLE + subject-ID clustered sandwich SE)
    p_df = panel_w4.merge(df_w4[["idauniq", "g_hl", "g_ps", "g_both"] + COVS_15], on="idauniq", how="inner").dropna().copy()
    w_dum = pd.get_dummies(p_df["wave"], prefix="w", drop_first=True, dtype=float)
    X_df = pd.concat([pd.Series(1.0, index=p_df.index, name="const"), p_df[["g_hl", "g_ps", "g_both"] + COVS_15], w_dum], axis=1)
    X_cl = X_df.to_numpy(dtype=float)
    y_cl = p_df["ev_hip"].to_numpy(dtype=float)
    off = np.log(np.maximum(0.1, p_df["dt_yr"].to_numpy(dtype=float)))
    # Standardize non-constant columns for numerical stability
    mu_c = X_cl[:, 1:].mean(axis=0); sd_c = X_cl[:, 1:].std(axis=0); sd_c[sd_c == 0] = 1.0
    Xs = X_cl.copy(); Xs[:, 1:] = (X_cl[:, 1:] - mu_c) / sd_c
    beta_cl = np.zeros(Xs.shape[1]); beta_cl[0] = -5.0
    for _ in range(40):
        eta = np.clip(Xs @ beta_cl + off, -25.0, 5.0)
        e_eta = np.exp(eta)
        p_hat = 1.0 - np.exp(-e_eta)
        p_hat = np.clip(p_hat, 1e-12, 1.0 - 1e-12)
        # Score: sum (y * e_eta * (1-p)/p - (1-y)*e_eta) * x
        w_score = y_cl * e_eta * (1.0 - p_hat) / p_hat - (1.0 - y_cl) * e_eta
        grad = Xs.T @ w_score
        # Expected Fisher information weight: e_eta^2 * (1-p) / p
        w_info = (e_eta ** 2) * (1.0 - p_hat) / p_hat
        H_info = (Xs * w_info[:, None]).T @ Xs
        step = np.linalg.solve(H_info + 1e-9 * np.eye(Xs.shape[1]), grad)
        beta_cl += step
        if np.max(np.abs(step)) < 1e-8:
            break
    # Evaluate exact score residuals & subject-ID clustered sandwich variance at converged MLE
    eta = np.clip(Xs @ beta_cl + off, -25.0, 5.0)
    e_eta = np.exp(eta)
    p_hat = np.clip(1.0 - np.exp(-e_eta), 1e-12, 1.0 - 1e-12)
    w_score = y_cl * e_eta * (1.0 - p_hat) / p_hat - (1.0 - y_cl) * e_eta
    w_info = (e_eta ** 2) * (1.0 - p_hat) / p_hat
    H_info = (Xs * w_info[:, None]).T @ Xs
    inv_H = np.linalg.inv(H_info)
    U_row = Xs * w_score[:, None]
    id_codes, _ = pd.factorize(p_df["idauniq"])
    n_ids = int(id_codes.max()) + 1
    U_cl = np.zeros((n_ids, Xs.shape[1]))
    np.add.at(U_cl, id_codes, U_row)
    cov_s = inv_H @ ((n_ids / max(1, n_ids - 1)) * (U_cl.T @ U_cl)) @ inv_H
    idx_both = list(X_df.columns).index("g_both")
    b_cl = float(beta_cl[idx_both] / sd_c[idx_both - 1])
    se_cl = float(math.sqrt(cov_s[idx_both, idx_both]) / sd_c[idx_both - 1])
    p_cl = 2.0 * su.norm_sf(b_cl / se_cl)
    add_sens("E10", f"Discrete-time CLogLog (ID-clustered robust SE, {len(p_df):,} person-waves)", None, (math.exp(b_cl), math.exp(b_cl - 1.96 * se_cl), math.exp(b_cl + 1.96 * se_cl), p_cl, n_ids, int(p_df["ev_hip"].sum())))

    # E11 Survey-weighted Cox (r4wtresp, Lin-Wei sandwich variance)
    dw = df_w4[df_w4["wt_resp"].notna() & (df_w4["wt_resp"] > 0)].copy()
    add_sens("E11", "Survey-weighted Cox (r4wtresp, Lin-Wei sandwich SE)", su.fit_cox(dw, "time_hip", "ev_hip", ["g_hl", "g_ps", "g_both"] + COVS_15, weights_col="wt_resp"))

    # E12a Fixed 6-year follow-up matching CHARLS (censor at 6.5 yr)
    # E12 Fixed 6.5-year follow-up horizon matching CHARLS median follow-up
    d6y = df_w4.copy()
    d6y["ev_6y"] = ((d6y["ev_hip"] == 1) & (d6y["time_hip"] <= 6.5)).astype(int)
    d6y["t_6y"] = np.minimum(d6y["time_hip"], 6.5)
    add_sens("E12", "Fixed 6.5-year follow-up horizon matching CHARLS median follow-up", su.fit_cox(d6y, "t_6y", "ev_6y", ["g_hl", "g_ps", "g_both"] + COVS_15))

    pd.DataFrame(rows).to_csv(os.path.join(TBL_DIR, "TableE4_ELSA_Sensitivity_Analyses.csv"), index=False)
    return rows


def run_china_uk_meta(summary_json: dict):
    """Inverse-variance fixed & random effects meta-analysis pooling CHARLS and ELSA."""
    # Exact locked CHARLS numbers (from verified CHARLS output)
    # CHARLS All >=45: Both aHR = 2.30 (1.49-3.55), logHR=0.8329, SE=(ln(3.55)-ln(1.49))/3.92
    # CHARLS >=60:     Both aHR = 2.62 (1.62-4.23)
    # CHARLS ADL:      Both aHR = 1.57 (1.31-1.89)
    # CHARLS Mort:     Both aHR = 1.81 (1.46-2.25)
    # CHARLS MedFall:  Both aHR = 1.13 (0.91-1.40)
    def from_ci(hr, lo, hi):
        b = math.log(hr)
        se = (math.log(hi) - math.log(lo)) / (2.0 * 1.959964)
        return b, se

    def pool_2(b1, se1, b2, se2):
        w1 = 1.0 / (se1 ** 2); w2 = 1.0 / (se2 ** 2)
        b_fe = (w1 * b1 + w2 * b2) / (w1 + w2)
        se_fe = math.sqrt(1.0 / (w1 + w2))
        q = w1 * (b1 - b_fe) ** 2 + w2 * (b2 - b_fe) ** 2
        from scipy.stats import chi2
        p_het = float(chi2.sf(q, df=1))
        i2 = max(0.0, (q - 1.0) / q) * 100.0 if q > 0 else 0.0
        c = (w1 + w2) - (w1 ** 2 + w2 ** 2) / (w1 + w2)
        tau2 = max(0.0, (q - 1.0) / c)
        wr1 = 1.0 / (se1 ** 2 + tau2); wr2 = 1.0 / (se2 ** 2 + tau2)
        b_re = (wr1 * b1 + wr2 * b2) / (wr1 + wr2)
        se_re = math.sqrt(1.0 / (wr1 + wr2))
        return {
            "fe_hr": math.exp(b_fe), "fe_lo": math.exp(b_fe - 1.96 * se_fe), "fe_hi": math.exp(b_fe + 1.96 * se_fe), "fe_p": 2.0 * su.norm_sf(b_fe / se_fe),
            "re_hr": math.exp(b_re), "re_lo": math.exp(b_re - 1.96 * se_re), "re_hi": math.exp(b_re + 1.96 * se_re), "re_p": 2.0 * su.norm_sf(b_re / se_re),
            "i2": i2, "p_het": p_het,
        }

    def parse_hr_ci(s):
        hr_s, rest = str(s).split(" (")
        lo_s, hi_s = rest.rstrip(")").split("–")
        hr, lo, hi = float(hr_s), float(lo_s), float(hi_s)
        return hr, lo, hi, from_ci(hr, lo, hi), f"{hr:.2f} ({lo:.2f}–{hi:.2f})"

    # Dynamically pull locked CHARLS Primary (Age >=60) estimates from Tables 2, 3, and S2!
    ch_tbl_dir = os.path.join(os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2])), "tables")
    t2 = pd.read_csv(os.path.join(ch_tbl_dir, "Table2_Primary_HipFracture_Cox_FineGray.csv"))
    t3 = pd.read_csv(os.path.join(ch_tbl_dir, "Table3_Cumulative_Exposure_and_Secondary_Outcomes.csv"))
    s2_tbl = pd.read_csv(os.path.join(ch_tbl_dir, "TableS2_Sensitivity_Analyses.csv"))

    ch_hip60_str = t2.loc[t2["Exposure Group"].str.startswith("Both"), "Model 3 Full aHR (95% CI)"].iloc[0]
    ch_hip45_str = s2_tbl.loc[s2_tbl["Code"] == "S1d", "Both aHR (95% CI)"].iloc[0]
    ch_adl60_str = t3.loc[t3["Section / Endpoint"].str.contains("ADL") & t3["Group"].str.startswith("Both"), "Model 3 Full aHR (95% CI)"].iloc[0]
    ch_mrt60_str = t3.loc[t3["Section / Endpoint"].str.contains("Mortality") & t3["Group"].str.startswith("Both"), "Model 3 Full aHR (95% CI)"].iloc[0]
    ch_fl60_str  = t3.loc[t3["Section / Endpoint"].str.contains("Fall") & t3["Group"].str.startswith("Both"), "Model 3 Full aHR (95% CI)"].iloc[0]

    _, _, _, b_hip60, s_hip60 = parse_hr_ci(ch_hip60_str)
    _, _, _, b_hip45, s_hip45 = parse_hr_ci(ch_hip45_str)
    _, _, _, b_adl60, s_adl60 = parse_hr_ci(ch_adl60_str)
    _, _, _, b_mrt60, s_mrt60 = parse_hr_ci(ch_mrt60_str)
    _, _, _, b_fl60,  s_fl60  = parse_hr_ci(ch_fl60_str)

    pairs = [
        ("Incident Hip Fracture (Age ≥60 CHARLS + ELSA W4)", b_hip60, (summary_json["w4_hip"]["both_cox"][4], summary_json["w4_hip"]["both_cox"][5]), s_hip60, su.fmt_hr(*summary_json["w4_hip"]["both_cox"][:3])),
        ("Incident Hip Fracture (All-Age CHARLS ≥45 Sens + ELSA W4 ≥60)", b_hip45, (summary_json["w4_hip"]["both_cox"][4], summary_json["w4_hip"]["both_cox"][5]), s_hip45, su.fmt_hr(*summary_json["w4_hip"]["both_cox"][:3])),
        ("All-Cause Mortality (CHARLS ≥60 + ELSA W4–W6 ONS)", b_mrt60, (summary_json["w4_mort_ons"]["both_cox"][4], summary_json["w4_mort_ons"]["both_cox"][5]), s_mrt60, su.fmt_hr(*summary_json["w4_mort_ons"]["both_cox"][:3])),
        ("Incident 6-Item ADL Disability (CHARLS ≥60 + ELSA W4)", b_adl60, (summary_json["w4_adl"]["both_cox"][4], summary_json["w4_adl"]["both_cox"][5]), s_adl60, su.fmt_hr(*summary_json["w4_adl"]["both_cox"][:3])),
        ("Medically Attended / Injurious Falls (CHARLS ≥60 + ELSA W4)", b_fl60, (summary_json["w4_fallinj"]["both_cox"][4], summary_json["w4_fallinj"]["both_cox"][5]), s_fl60, su.fmt_hr(*summary_json["w4_fallinj"]["both_cox"][:3])),
    ]
    rows = []
    print("\n=== China (CHARLS) + UK (ELSA) Cross-Continental Pooled Meta-Analysis ===")
    for lbl, (b1, s1), (b2, s2), ch_s, uk_s in pairs:
        mp = pool_2(b1, s1, b2, s2)
        rows.append({
            "Outcome / Comparison": lbl,
            "CHARLS (China) aHR": ch_s,
            "ELSA (UK) aHR": uk_s,
            "Pooled Random-Effects aHR (95% CI)": su.fmt_hr(mp["re_hr"], mp["re_lo"], mp["re_hi"]),
            "Pooled P": su.fmt_p(mp["re_p"]),
            "I² (%)": f"{mp['i2']:.1f}%",
            "P_heterogeneity": su.fmt_p(mp["p_het"]),
        })
        print(f"  {lbl}: CHARLS={ch_s} | ELSA={uk_s} => Pooled RE={su.fmt_hr(mp['re_hr'], mp['re_lo'], mp['re_hi'])} (P={su.fmt_p(mp['re_p'])}, I2={mp['i2']:.1f}%, P_het={su.fmt_p(mp['p_het'])})")
    pd.DataFrame(rows).to_csv(os.path.join(TBL_DIR, "TableE5_China_UK_Meta_Comparison.csv"), index=False)


def main():
    df_w4 = add_dummies(pd.read_csv(os.path.join(DATA_DIR, "elsa_w4_4yr_main.csv")))
    df_w4_ext = pd.read_csv(os.path.join(DATA_DIR, "elsa_w4_4yr_ext_unable.csv"))
    panel_w4 = pd.read_csv(os.path.join(DATA_DIR, "elsa_w4_4yr_panel.csv"))

    print("=== Covariate missingness in ELSA W4 (N=%d) ===" % len(df_w4))
    miss_w4 = {c: int(df_w4[c].isna().sum()) for c in COVS_15 + ["osteo"] if df_w4[c].isna().sum() > 0}
    print(" ", miss_w4)

    build_baseline_table(df_w4, "w4")
    summary_json, _ = run_primary_and_secondary(df_w4)
    run_subgroups(df_w4)
    run_sensitivity_analyses(df_w4, df_w4_ext, panel_w4)
    run_china_uk_meta(summary_json)

    with open(os.path.join(TBL_DIR, "elsa_step2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, default=str)
    print("\n[ELSA Step 2] Completed successfully.")


if __name__ == "__main__":
    main()
