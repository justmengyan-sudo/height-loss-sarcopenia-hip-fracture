from __future__ import annotations
from pathlib import Path
"""Step 3: Strict TRIPOD Type 3 Cross-National External Validation (CHARLS -> ELSA).
Implements true two-step external validation at the shared 6-year horizon (plus 10-year discrimination):
  - Primary Transport: Harmonized AWGS 2019 sarcopenia cutoff in BOTH CHARLS & ELSA (exact feature parity)
  - Secondary Transport: Region-specific EWGSOP2 cutoff in ELSA (clinical guideline transport)
  - Step A (Original Frozen Model): Freezes CHARLS beta AND CHARLS 6-year baseline hazard H0_CHARLS(6)
    (and competing-risk Cause-Specific CIF_CHARLS(6)) with ZERO updating from ELSA.
  - Step B (Baseline-Updated / Recalibration-in-the-Large): Updates scalar baseline hazard in ELSA while
    keeping CHARLS linear predictor frozen; reports calibration slope, updated O/E, and Top-20% risk stratification.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "charls"))
import survival_utils as su

CHARLS_CSV = os.path.join(os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2])), "data", "cohort_strict_main.csv")
CHARLS_ALL45_CSV = os.path.join(os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2])), "data", "cohort_all_age45_sens.csv")
ELSA_DIR = os.path.join(os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2])), "elsa_validation")
DATA_DIR = os.path.join(ELSA_DIR, "data")
TBL_DIR = os.path.join(ELSA_DIR, "tables")

# Strictly harmonized 17-feature specification identical to CHARLS internal 05_prediction_iecv_and_ml.py
M0_COLS = [
    "age", "female", "rural", "bmi", "base_ht",
    "n_chron", "arthr", "fall_bl", "pain", "sight_poor", "smoke", "drink",
]
M1_COLS = M0_COLS + ["grip_max", "chair_sec", "ps"]
M2_COLS = M1_COLS + ["hl_05", "g_both"]


def load_harmonized_charls(csv_path: str = CHARLS_CSV) -> pd.DataFrame:
    c = pd.read_csv(csv_path)
    return pd.DataFrame({
        "age": c["age15"], "female": c["female"], "rural": c["rural"],
        "bmi": c["bmi15"], "base_ht": c["base_ht_cm"], "n_chron": c["comorb"],
        "arthr": c["arth15"], "fall_bl": c["prior_fall15"], "pain": c["back_waist_pain15"],
        "sight_poor": c["poor_vision15"], "smoke": c["smoke"], "drink": c["drink"],
        "grip_max": c["grip3"], "chair_sec": c["chair3"], "ps": c["psarc3"],
        "hl_05": c["hl_pos"],
        "g_both": ((c["hl_pos"] == 1) & (c["psarc3"] == 1)).astype(float),
        "time": c["t_hip"], "event": c["e_hip"], "status_cr": c["s_hip"],
    })


def load_harmonized_elsa(tag: str, sarc_col: str = "ps_awgs") -> pd.DataFrame:
    e = pd.read_csv(os.path.join(DATA_DIR, f"elsa_{tag}_main.csv"))
    ps = e[sarc_col]
    return pd.DataFrame({
        "age": e["age"], "female": e["female"], "rural": e["rural"],
        "bmi": e["bmi"], "base_ht": e["base_ht"], "n_chron": e["n_chron"],
        "arthr": e["arthr"], "fall_bl": e["fall_bl"], "pain": e["pain"],
        "sight_poor": e["sight_poor"], "smoke": e["smoke"], "drink": e["drink"],
        "grip_max": e["grip_max"], "chair_sec": e["chair_sec"], "ps": ps,
        "hl_05": e["hl_05"],
        "g_both": ((e["hl_05"] == 1) & (ps == 1)).astype(float),
        "time": e["time_hip"], "event": e["ev_hip"], "status_cr": e["status_cr_any"],
    })


def harrell_c(t: np.ndarray, e: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(t)
    t = t[order]; e = e[order]; s = score[order]
    conc = 0.0; perm = 0.0
    for i in range(len(t)):
        if e[i] == 1:
            mask = t > t[i]
            if not np.any(mask):
                continue
            sj = s[mask]
            perm += len(sj)
            conc += np.sum(s[i] > sj) + 0.5 * np.sum(s[i] == sj)
    return float(conc / perm) if perm > 0 else np.nan


def ipcw_auc(t: np.ndarray, e: np.ndarray, score: np.ndarray, horizon: float) -> float:
    uniq = np.sort(np.unique(t))
    g_map = {}; g = 1.0
    for ut in uniq:
        ar = np.sum(t >= ut); cs = np.sum((t == ut) & (e == 0))
        if ar > 0:
            g *= (1.0 - cs / ar)
        g_map[ut] = max(g, 1e-4)
    def get_g(tv):
        idx = np.searchsorted(uniq, tv, side="right") - 1
        return g_map[uniq[idx]] if idx >= 0 else 1.0

    cases = np.where((e == 1) & (t <= horizon))[0]
    ctrls = np.where(t > horizon)[0]
    if len(cases) < 5 or len(ctrls) < 10:
        return np.nan
    w_case = np.array([1.0 / get_g(t[i]) for i in cases])
    num = 0.0; den = 0.0; sc_ctrl = score[ctrls]
    for k, ci in enumerate(cases):
        sc_i = score[ci]
        num += w_case[k] * (np.sum(sc_i > sc_ctrl) + 0.5 * np.sum(sc_i == sc_ctrl))
        den += w_case[k] * len(ctrls)
    return float(num / den) if den > 0 else np.nan


def breslow_h0_at(t: np.ndarray, e: np.ndarray, lp: np.ndarray, horizon: float) -> float:
    uniq_ev = np.sort(np.unique(t[(e == 1) & (t <= horizon)]))
    exp_lp = np.exp(np.clip(lp, -10.0, 10.0))
    h0 = 0.0
    for ut in uniq_ev:
        d_k = np.sum((t == ut) & (e == 1))
        rs = np.sum(exp_lp[t >= ut])
        if rs > 0:
            h0 += d_k / rs
    return float(h0)


def fit_cs_cif_6yr_frozen(tr_s: pd.DataFrame, ex_s: pd.DataFrame, cols: list[str], beta1: np.ndarray):
    """Compute frozen CHARLS 6-year Cause-Specific Integrated CIF_1(6 | x) transported to ELSA."""
    t_tr = tr_s["time"].to_numpy(float)
    s_tr = tr_s["status_cr"].to_numpy(int)
    e1_tr = (s_tr == 1).astype(float)
    e2_tr = (s_tr == 2).astype(float)

    # Fit Cause 2 (competing death) strictly on CHARLS
    cph2 = CoxPHFitter(penalizer=0.002)
    df2 = tr_s[cols].copy(); df2["time"] = t_tr; df2["e2"] = e2_tr
    cph2.fit(df2, duration_col="time", event_col="e2")
    beta2 = cph2.params_.reindex(cols).to_numpy(float)

    lp1_tr = tr_s[cols].to_numpy(float) @ beta1
    lp2_tr = tr_s[cols].to_numpy(float) @ beta2
    lp1_ex = ex_s[cols].to_numpy(float) @ beta1
    lp2_ex = ex_s[cols].to_numpy(float) @ beta2

    exp1_tr = np.exp(np.clip(lp1_tr, -10, 10))
    exp2_tr = np.exp(np.clip(lp2_tr, -10, 10))
    exp1_ex = np.exp(np.clip(lp1_ex, -10, 10))
    exp2_ex = np.exp(np.clip(lp2_ex, -10, 10))

    uniq_t = np.sort(np.unique(t_tr[((s_tr == 1) | (s_tr == 2)) & (t_tr <= 6.0)]))
    n_ex = len(ex_s)
    H1_cum = np.zeros(n_ex)
    H2_cum = np.zeros(n_ex)
    cif1 = np.zeros(n_ex)

    for ut in uniq_t:
        d1 = np.sum((t_tr == ut) & (s_tr == 1))
        d2 = np.sum((t_tr == ut) & (s_tr == 2))
        rs1 = np.sum(exp1_tr[t_tr >= ut])
        rs2 = np.sum(exp2_tr[t_tr >= ut])
        dh1 = (d1 / rs1) * exp1_ex if (d1 > 0 and rs1 > 0) else 0.0
        dh2 = (d2 / rs2) * exp2_ex if (d2 > 0 and rs2 > 0) else 0.0
        surv_prev = np.exp(-(H1_cum + H2_cum))
        if d1 > 0 and rs1 > 0:
            cif1 += surv_prev * dh1
        H1_cum += dh1
        H2_cum += dh2
    return np.clip(cif1, 0.0, 1.0)


def fit_and_transport(train_df: pd.DataFrame, ext_df: pd.DataFrame, cols: list[str], model_type: str = "cox"):
    tr = train_df[cols + ["time", "event", "status_cr"]].copy()
    ex = ext_df[cols + ["time", "event", "status_cr"]].copy()
    # Strictly zero leakage: impute & standardize using CHARLS train statistics only
    meds = tr[cols].median()
    tr[cols] = tr[cols].fillna(meds)
    ex[cols] = ex[cols].fillna(meds)
    mu = tr[cols].mean()
    sd = tr[cols].std().replace(0, 1.0)
    tr_s = tr.copy(); tr_s[cols] = (tr[cols] - mu) / sd
    ex_s = ex.copy(); ex_s[cols] = (ex[cols] - mu) / sd

    cph = CoxPHFitter(penalizer=0.0 if model_type == "cox" else 0.002, l1_ratio=0.0 if model_type == "cox" else 0.5)
    cph.fit(tr_s[cols + ["time", "event"]], duration_col="time", event_col="event")
    beta = cph.params_.reindex(cols).to_numpy(float)

    lp_tr = tr_s[cols].to_numpy(float) @ beta
    lp_ex = ex_s[cols].to_numpy(float) @ beta

    t_tr = tr["time"].to_numpy(float); e_tr = tr["event"].to_numpy(float)
    t_ex = ex["time"].to_numpy(float); e_ex = ex["event"].to_numpy(float); s_ex = ex["status_cr"].to_numpy(int)

    # Calibration slope in ELSA (slope of ELSA outcome on frozen CHARLS linear predictor)
    cal_fit = su.fit_cox(pd.DataFrame({"time": t_ex, "event": e_ex, "lp": lp_ex}), "time", "event", ["lp"])
    cal_slope = float(cal_fit["res"]["lp"][4])
    cal_se = float(cal_fit["res"]["lp"][5])

    # STEP A: UNMODIFIED FROZEN CHARLS 6-YEAR PREDICTED PROBABILITIES (ZERO ELSA UPDATING!)
    h0_tr_6 = breslow_h0_at(t_tr, e_tr, lp_tr, 6.0)
    p6_frozen_cox = 1.0 - np.exp(-h0_tr_6 * np.exp(np.clip(lp_ex, -10.0, 10.0)))
    p6_frozen_cif = fit_cs_cif_6yr_frozen(tr_s, ex_s, cols, beta)

    # Observed 6-year incidence in ELSA (both KM and Aalen-Johansen CIF with available competing deaths)
    ts_km, cif_km = su.km_cumulative_incidence(t_ex, e_ex)
    obs6_km = float(cif_km[np.searchsorted(ts_km, 6.0, side="right") - 1])
    obs10_km = float(cif_km[np.searchsorted(ts_km, 10.0, side="right") - 1])
    ts_aj, cif_aj = su.aalen_johansen_cif(t_ex, s_ex)
    obs6_aj = float(cif_aj[np.searchsorted(ts_aj, 6.0, side="right") - 1])

    oe6_frozen_cox = float(obs6_km / np.mean(p6_frozen_cox)) if np.mean(p6_frozen_cox) > 0 else np.nan
    oe6_frozen_cif = float(obs6_aj / np.mean(p6_frozen_cif)) if np.mean(p6_frozen_cif) > 0 else np.nan

    # STEP B: BASELINE-UPDATED (RECALIBRATION-IN-THE-LARGE) AT 6 YR & 10 YR
    h0_ex_6 = breslow_h0_at(t_ex, e_ex, lp_ex, 6.0)
    h0_ex_10 = breslow_h0_at(t_ex, e_ex, lp_ex, 10.0)
    p6_upd = 1.0 - np.exp(-h0_ex_6 * np.exp(np.clip(lp_ex, -10.0, 10.0)))
    p10_upd = 1.0 - np.exp(-h0_ex_10 * np.exp(np.clip(lp_ex, -10.0, 10.0)))
    oe6_upd = float(obs6_km / np.mean(p6_upd)) if np.mean(p6_upd) > 0 else np.nan
    oe10_upd = float(obs10_km / np.mean(p10_upd)) if np.mean(p10_upd) > 0 else np.nan

    # Top 20% risk stratification (depends ONLY on frozen LP ranking!)
    q80 = np.quantile(lp_ex, 0.80)
    top20 = lp_ex >= q80
    cap20 = 100.0 * float(e_ex[top20].sum() / max(1, e_ex.sum()))
    ts_t, cf_t = su.km_cumulative_incidence(t_ex[top20], e_ex[top20])
    ts_b, cf_b = su.km_cumulative_incidence(t_ex[~top20], e_ex[~top20])
    r6_t20 = 100.0 * float(cf_t[np.searchsorted(ts_t, 6.0, side="right") - 1])
    r6_b80 = 100.0 * float(cf_b[np.searchsorted(ts_b, 6.0, side="right") - 1])
    r10_t20 = 100.0 * float(cf_t[np.searchsorted(ts_t, 10.0, side="right") - 1])
    r10_b80 = 100.0 * float(cf_b[np.searchsorted(ts_b, 10.0, side="right") - 1])

    return {
        "c_index": harrell_c(t_ex, e_ex, lp_ex),
        "auc6_cox": ipcw_auc(t_ex, e_ex, lp_ex, 6.0),
        "auc10_cox": ipcw_auc(t_ex, e_ex, lp_ex, 10.0),
        "auc6_frozen_cif": ipcw_auc(t_ex, e_ex, p6_frozen_cif, 6.0),
        "cal_slope": cal_slope, "cal_se": cal_se,
        "obs6_km": obs6_km, "obs6_aj": obs6_aj,
        "pred6_frozen_cox_mean": float(np.mean(p6_frozen_cox)),
        "pred6_frozen_cif_mean": float(np.mean(p6_frozen_cif)),
        "oe6_frozen_cox": oe6_frozen_cox, "oe6_frozen_cif": oe6_frozen_cif,
        "oe6_upd": oe6_upd, "oe10_upd": oe10_upd,
        "top20_capture_pct": cap20,
        "r6_t20": r6_t20, "r6_b80": r6_b80,
        "r10_t20": r10_t20, "r10_b80": r10_b80,
        "lp_ex": lp_ex, "p6_frozen_cox": p6_frozen_cox, "p6_frozen_cif": p6_frozen_cif, "p6_upd": p6_upd,
        "t_ex": t_ex, "e_ex": e_ex, "s_ex": s_ex,
    }


def boot_ci_and_delta(res_base: dict, res_new: dict, n_boot: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = res_new["t_ex"]; e = res_new["e_ex"]
    s0 = res_base["lp_ex"]; s1 = res_new["lp_ex"]
    n = len(t)
    c_arr = []; d_arr = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        c0 = harrell_c(t[idx], e[idx], s0[idx])
        c1 = harrell_c(t[idx], e[idx], s1[idx])
        c_arr.append(c1); d_arr.append(c1 - c0)
    c_lo, c_hi = np.nanpercentile(c_arr, [2.5, 97.5])
    d_lo, d_hi = np.nanpercentile(d_arr, [2.5, 97.5])
    return (float(c_lo), float(c_hi)), (float(np.nanmean(d_arr)), float(d_lo), float(d_hi))


def quintile_points(p_pred: np.ndarray, t: np.ndarray, e: np.ndarray, s_cr: np.ndarray, horizon: float, use_aj: bool = True):
    q_bins = pd.qcut(p_pred, q=5, duplicates="drop")
    pts = []
    for b in q_bins.categories:
        mask = np.asarray(q_bins == b)
        if use_aj:
            ts_b, cf_b = su.aalen_johansen_cif(t[mask], s_cr[mask])
        else:
            ts_b, cf_b = su.km_cumulative_incidence(t[mask], e[mask])
        obs_b = float(cf_b[np.searchsorted(ts_b, horizon, side="right") - 1])
        pts.append({"pred": float(np.mean(p_pred[mask])), "obs": obs_b, "n": int(mask.sum()), "ev": int(e[mask].sum())})
    return pts


def main():
    ch_60 = load_harmonized_charls(CHARLS_CSV)

    # Primary transport: Harmonized AWGS 2019 in both cohorts; Secondary: Region-specific EWGSOP2 in ELSA
    ext_sets = [
        ("ELSA W4 (AWGS-Harmonized, Primary Transport)", load_harmonized_elsa("w4_4yr", "ps_awgs")),
        ("ELSA W4 (EWGSOP2 Region-Specific, Sensitivity)", load_harmonized_elsa("w4_4yr", "ps_ewgsop2")),
    ]

    rows = []
    cal_export = {}

    for deriv_name, tr_df in [("CHARLS Primary ≥60 (N=5,479)", ch_60)]:
        for ext_name, ex_df in ext_sets:
            res0 = fit_and_transport(tr_df, ex_df, M0_COLS, "cox")
            specs = [
                ("Model A: Harmonized Clinical Base (Cox)", M0_COLS, "cox"),
                ("Model B: +Single-Visit Grip/Chair/PS (Cox)", M1_COLS, "cox"),
                ("Model C: +Longitudinal Height Loss & Both (Cox)", M2_COLS, "cox"),
                ("Model C: +Longitudinal Height Loss & Both (Elastic-Net α = 0.5)", M2_COLS, "enet"),
            ]
            print(f"\n=== TRIPOD Type 3: {deriv_name} -> {ext_name} ===")
            for m_lbl, m_cols, m_type in specs:
                r = res0 if (m_cols == M0_COLS and m_type == "cox") else fit_and_transport(tr_df, ex_df, m_cols, m_type)
                (c_lo, c_hi), (_, d_lo, d_hi) = boot_ci_and_delta(res0, r, n_boot=300, seed=42)
                delta_s = "Reference" if (m_cols == M0_COLS and m_type == "cox") else f"{r['c_index']-res0['c_index']:+.3f} ({d_lo:+.3f} to {d_hi:+.3f})"
                rows.append({
                    "External Validation Cohort": ext_name,
                    "Model": m_lbl,
                    "Cause-Specific Cox C-index (95% CI)": f"{r['c_index']:.3f} ({c_lo:.3f}–{c_hi:.3f})",
                    "Cox ΔC vs Model A (95% CI)": delta_s,
                    "Cox Score 6-yr AUC": f"{r['auc6_cox']:.3f}",
                    "Cox Score 10-yr AUC": f"{r['auc10_cox']:.3f}",
                    "Frozen 6-yr CIF Score AUC": f"{r['auc6_frozen_cif']:.3f}",
                    "Cox Calibration Slope (95% CI)": f"{r['cal_slope']:.2f} ({r['cal_slope']-1.96*r['cal_se']:.2f}–{r['cal_slope']+1.96*r['cal_se']:.2f})",
                    "Step 1 Frozen 6-yr Cox O/E (KM)": f"{r['oe6_frozen_cox']:.2f}",
                    "Step 2 Recalibrated 6-yr Cox O/E (KM)": f"{r['oe6_upd']:.2f}",
                    "Frozen 6-yr CIF O/E (Available-Death AJ)": f"{r['oe6_frozen_cif']:.2f}",
                    "Cox Top 20% Capture (%)": f"{r['top20_capture_pct']:.1f}%",
                    "Top 20% vs Bottom 80% 10-yr Risk": f"{r['r10_t20']:.2f}% vs {r['r10_b80']:.2f}%",
                })
                print(f"  {m_lbl:62s} | CoxC={r['c_index']:.3f} | CoxAUC6={r['auc6_cox']:.3f} AUC10={r['auc10_cox']:.3f} | CifAUC6={r['auc6_frozen_cif']:.3f} | Slope={r['cal_slope']:.2f} | Step1_Cox6_OE={r['oe6_frozen_cox']:.2f} -> Step2_Cox6_OE={r['oe6_upd']:.2f} | FrozenCIF6_OE={r['oe6_frozen_cif']:.2f}")

                if deriv_name.startswith("CHARLS Primary") and ext_name.startswith("ELSA W4 (AWGS"):
                    if m_lbl == "Model C: +Longitudinal Height Loss & Both (Cox)":
                        q80_m = np.quantile(r["lp_ex"], 0.80)
                        m_top = r["lp_ex"] >= q80_m
                        ts_t, cf_t = su.km_cumulative_incidence(r["t_ex"][m_top], r["e_ex"][m_top])
                        ts_b, cf_b = su.km_cumulative_incidence(r["t_ex"][~m_top], r["e_ex"][~m_top])
                        rticks = [0, 2, 4, 6, 8, 10]
                        cal_export["m2_cox"] = {
                            "c_index": r["c_index"], "auc6_cox": r["auc6_cox"], "auc10_cox": r["auc10_cox"],
                            "auc6_frozen_cif": r["auc6_frozen_cif"],
                            "cal_slope": r["cal_slope"], "oe6_frozen_cox": r["oe6_frozen_cox"],
                            "oe6_frozen_cif": r["oe6_frozen_cif"], "oe6_upd": r["oe6_upd"],
                            "top20_capture_pct": r["top20_capture_pct"],
                            "r6_t20": r["r6_t20"], "r6_b80": r["r6_b80"],
                            "r10_t20": r["r10_t20"], "r10_b80": r["r10_b80"],
                            "top20_km": {
                                "t": [float(x) for x in ts_t], "cif": [float(x) for x in cf_t],
                                "n": int(m_top.sum()), "events": int(r["e_ex"][m_top].sum()),
                                "at_risk": {str(xt): int((r["t_ex"][m_top] >= xt).sum()) for xt in rticks},
                            },
                            "bot80_km": {
                                "t": [float(x) for x in ts_b], "cif": [float(x) for x in cf_b],
                                "n": int((~m_top).sum()), "events": int(r["e_ex"][~m_top].sum()),
                                "at_risk": {str(xt): int((r["t_ex"][~m_top] >= xt).sum()) for xt in rticks},
                            },
                            "frozen_6yr_cox_pts": quintile_points(r["p6_frozen_cox"], r["t_ex"], r["e_ex"], r["s_ex"], 6.0, use_aj=False),
                            "updated_6yr_cox_pts": quintile_points(r["p6_upd"], r["t_ex"], r["e_ex"], r["s_ex"], 6.0, use_aj=False),
                        }
                    elif "Elastic-Net" in m_lbl:
                        cal_export["m2_enet"] = {
                            "c_index": r["c_index"], "auc6_cox": r["auc6_cox"], "auc10_cox": r["auc10_cox"],
                            "auc6_frozen_cif": r["auc6_frozen_cif"],
                            "cal_slope": r["cal_slope"], "oe6_frozen_cox": r["oe6_frozen_cox"],
                            "oe6_frozen_cif": r["oe6_frozen_cif"], "oe6_upd": r["oe6_upd"],
                            "top20_capture_pct": r["top20_capture_pct"],
                            "r10_t20": r["r10_t20"], "r10_b80": r["r10_b80"],
                            "frozen_6yr_cox_pts": quintile_points(r["p6_frozen_cox"], r["t_ex"], r["e_ex"], r["s_ex"], 6.0, use_aj=False),
                            "updated_6yr_cox_pts": quintile_points(r["p6_upd"], r["t_ex"], r["e_ex"], r["s_ex"], 6.0, use_aj=False),
                        }

    pd.DataFrame(rows).to_csv(os.path.join(TBL_DIR, "TableE6_CHARLS_to_ELSA_External_Prediction.csv"), index=False)
    with open(os.path.join(TBL_DIR, "elsa_external_cal_plotdata.json"), "w", encoding="utf-8") as f:
        json.dump(cal_export, f, indent=2)
    print("\n[ELSA Step 3] Strict TRIPOD Type 3 two-step external validation completed.")


if __name__ == "__main__":
    main()
