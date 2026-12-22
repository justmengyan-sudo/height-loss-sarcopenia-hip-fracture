from __future__ import annotations
import os
"""Step 5: TRIPOD-Compliant Competing-Risk Prediction Evaluation (Model A -> Model B -> Model C)
via Internal-External Geographic Cross-Validation (3-Region IECV & 5-Fold Province CV),
Competing-Risk Absolute Probability (Cause-Specific Integrated CIF), Aalen-Johansen Calibration,
Competing-Risk DCA & Referral Utility, Province-Clustered Out-of-Bag Refitting Bootstrap
for Model Delta Uncertainty (Table S4b), Elastic-Net-Cox (l1_ratio=0.5),
and Exploratory Unsupervised K-Means Phenotyping (named strictly by baseline features).

Generates:
- Figure 5 (4-panel: 6-yr Competing-Risk ROC, Competing-Risk Calibration, 2%-6% Competing-Risk DCA, Exploratory SHAP)
- Supplementary Table S4 (Full IECV & Province-CV competing-risk performance across All, >=60, Rural, Single-Visit)
- Supplementary Table S4b (Province-Clustered OOB Refitting Bootstrap 95% CIs for Model B/C vs Model A)
- Supplementary Figure S2 (Exploratory Unsupervised K-Means Phenotypes named strictly by baseline traits)
"""
import json, math, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from lifelines import CoxPHFitter
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")

PROJ = Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJ / "scripts"))
import survival_utils as su

M0_ALL = ["age15", "female", "rural", "bmi15", "base_ht_cm", "comorb", "arth15", "prior_fall15", "back_waist_pain15", "poor_vision15", "smoke", "drink"]
M0_RUR = [c for c in M0_ALL if c != "rural"]
M1_ADD = ["grip3", "chair3", "psarc3"]
M2_ADD = ["hl_pos", "both_flag"]

def aj_cif_at(T: np.ndarray, S: np.ndarray, tau: float) -> float:
    """Exact Aalen-Johansen competing-risk CIF (status==1 vs competing status==2) at horizon tau."""
    if len(T) == 0 or np.sum(S == 1) == 0:
        return 0.0
    ts, cifs = su.aalen_johansen_cif(T, S)
    idx = np.searchsorted(ts, tau, side="right") - 1
    return float(cifs[idx]) if idx >= 0 else 0.0

def cr_ipcw_auc_and_brier(T: np.ndarray, S: np.ndarray, risk: np.ndarray, tau: float) -> tuple[float, float]:
    """Competing-risk IPCW time-dependent AUC and Brier score at horizon tau (Blanche et al., Stat Med 2013)."""
    uniq_t = np.sort(np.unique(T))
    G_map, g = {}, 1.0
    for t in uniq_t:
        ar = np.sum(T >= t)
        cs = np.sum((T == t) & (S == 0))
        if ar > 0:
            g *= (1.0 - cs / ar)
        G_map[t] = max(g, 1e-4)
    def get_G(tv):
        idx = np.searchsorted(uniq_t, tv, side="right") - 1
        return G_map[uniq_t[idx]] if idx >= 0 else 1.0

    G_tau = get_G(tau)
    cases = (S == 1) & (T <= tau)
    ctrl_alive = T > tau
    ctrl_dead = (S == 2) & (T <= tau)
    if np.sum(cases) == 0 or (np.sum(ctrl_alive) + np.sum(ctrl_dead)) == 0:
        return np.nan, np.nan

    w_case = np.array([1.0 / get_G(t) for t in T[cases]])
    r_case = risk[cases]
    r_ctrl = np.concatenate([risk[ctrl_alive], risk[ctrl_dead]])
    w_ctrl = np.concatenate([
        np.full(int(np.sum(ctrl_alive)), 1.0 / G_tau),
        np.array([1.0 / get_G(t) for t in T[ctrl_dead]])
    ])

    diff = r_case[:, None] - r_ctrl[None, :]
    w_mat = w_case[:, None] * w_ctrl[None, :]
    auc = float(np.sum(w_mat * ((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float))) / np.sum(w_mat))
    b_num = np.sum(w_case * (1.0 - r_case) ** 2) + np.sum(w_ctrl * (0.0 - r_ctrl) ** 2)
    brier = float(b_num / len(T))
    return auc, brier

def cr_ipcw_roc_curve(T: np.ndarray, S: np.ndarray, risk: np.ndarray, tau: float):
    """Competing-risk IPCW ROC coordinates (FPR, TPR) at horizon tau."""
    uniq_t = np.sort(np.unique(T))
    G_map, g = {}, 1.0
    for t in uniq_t:
        ar = np.sum(T >= t)
        cs = np.sum((T == t) & (S == 0))
        if ar > 0:
            g *= (1.0 - cs / ar)
        G_map[t] = max(g, 1e-4)
    def get_G(tv):
        idx = np.searchsorted(uniq_t, tv, side="right") - 1
        return G_map[uniq_t[idx]] if idx >= 0 else 1.0

    G_tau = get_G(tau)
    cases = (S == 1) & (T <= tau)
    ctrl_alive = T > tau
    ctrl_dead = (S == 2) & (T <= tau)
    w_case = np.array([1.0 / get_G(t) for t in T[cases]])
    r_case = risk[cases]
    r_ctrl = np.concatenate([risk[ctrl_alive], risk[ctrl_dead]])
    w_ctrl = np.concatenate([
        np.full(int(np.sum(ctrl_alive)), 1.0 / G_tau),
        np.array([1.0 / get_G(t) for t in T[ctrl_dead]])
    ])
    thrs = np.quantile(risk, np.linspace(1.0, 0.0, 80))
    fprs, tprs = [0.0], [0.0]
    w_c_sum, w_k_sum = float(np.sum(w_case)), float(np.sum(w_ctrl))
    for th in thrs:
        tprs.append(float(np.sum(w_case[r_case >= th]) / w_c_sum))
        fprs.append(float(np.sum(w_ctrl[r_ctrl >= th]) / w_k_sum))
    fprs.append(1.0); tprs.append(1.0)
    return np.array(fprs), np.array(tprs)

def cause_specific_cif_predict(T_tr, S_tr, lp1_tr, lp1_te, lp2_tr, lp2_te, horizons=(3.0, 5.0, 6.0)):
    """Exact Cause-Specific Competing-Risk CIF Integration accounting for competing mortality hazard."""
    lp1_tr_c = lp1_tr - np.mean(lp1_tr)
    lp1_te_c = lp1_te - np.mean(lp1_tr)
    lp2_tr_c = lp2_tr - np.mean(lp2_tr)
    lp2_te_c = lp2_te - np.mean(lp2_tr)

    exp1_tr = np.exp(np.clip(lp1_tr_c, -15, 15))
    exp2_tr = np.exp(np.clip(lp2_tr_c, -15, 15))
    exp1_te = np.exp(np.clip(lp1_te_c, -15, 15))
    exp2_te = np.exp(np.clip(lp2_te_c, -15, 15))

    ev_times = np.sort(np.unique(T_tr[S_tr > 0]))
    dH01 = np.zeros(len(ev_times))
    dH02 = np.zeros(len(ev_times))
    for k, t in enumerate(ev_times):
        at_risk = (T_tr >= t)
        d1 = np.sum((T_tr == t) & (S_tr == 1))
        d2 = np.sum((T_tr == t) & (S_tr == 2))
        if d1 > 0:
            r1 = np.sum(exp1_tr[at_risk])
            if r1 > 0:
                dH01[k] = d1 / r1
        if d2 > 0:
            r2 = np.sum(exp2_tr[at_risk])
            if r2 > 0:
                dH02[k] = d2 / r2

    H01_prev = np.concatenate([[0.0], np.cumsum(dH01)[:-1]])
    H02_prev = np.concatenate([[0.0], np.cumsum(dH02)[:-1]])

    preds = {}
    for h in horizons:
        mask = ev_times <= h
        if not np.any(mask):
            preds[h] = np.zeros(len(lp1_te_c))
            continue
        cum_haz_prev = np.outer(exp1_te, H01_prev[mask]) + np.outer(exp2_te, H02_prev[mask])
        S_prev = np.exp(-np.clip(cum_haz_prev, 0, 50))
        dH1_te = np.outer(exp1_te, dH01[mask])
        preds[h] = np.clip(np.sum(S_prev * dH1_te, axis=1), 1e-6, 0.999999)
    return lp1_te_c, preds

def fit_predict_fold(tr_df, te_df, cols, model_type="cox", ridge=0.0):
    """Strictly zero-leakage fold fit & predict for BOTH Cause 1 (HipFx) and Cause 2 (Death)."""
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(tr_df[cols].to_numpy(dtype=float))
    X_te = imp.transform(te_df[cols].to_numpy(dtype=float))
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    T_tr = tr_df["t_hip"].to_numpy(dtype=float)
    S_tr = tr_df["s_hip"].to_numpy(dtype=int)
    E1_tr = (S_tr == 1).astype(int)
    E2_tr = (S_tr == 2).astype(int)

    if model_type in ("cox", "ridge_cox"):
        tr1 = pd.DataFrame(X_tr_s, columns=cols)
        tr1["t_hip"], tr1["e1"] = T_tr, E1_tr
        fit1 = su.fit_cox(tr1, "t_hip", "e1", cols, ridge=(2.0 if model_type == "ridge_cox" else ridge))
        lp1_tr = X_tr_s @ fit1["beta"]
        lp1_te = X_te_s @ fit1["beta"]
    elif model_type == "enet_cox":
        tr1 = pd.DataFrame(X_tr_s, columns=cols)
        tr1["t_hip"], tr1["e1"] = T_tr, E1_tr
        cph = CoxPHFitter(penalizer=0.002, l1_ratio=0.5)
        cph.fit(tr1, duration_col="t_hip", event_col="e1")
        lp1_tr = cph.predict_log_partial_hazard(pd.DataFrame(X_tr_s, columns=cols)).to_numpy(dtype=float)
        lp1_te = cph.predict_log_partial_hazard(pd.DataFrame(X_te_s, columns=cols)).to_numpy(dtype=float)
    elif model_type == "xgb_cox":
        y_xgb = np.where(E1_tr == 1, T_tr, -T_tr)
        dtr = xgb.DMatrix(X_tr_s, label=y_xgb)
        dte = xgb.DMatrix(X_te_s)
        params = {
            "objective": "survival:cox", "eval_metric": "cox-nloglik",
            "max_depth": 2, "learning_rate": 0.03, "subsample": 0.75,
            "colsample_bytree": 0.75, "min_child_weight": 15,
            "reg_lambda": 5.0, "reg_alpha": 1.0, "seed": 42, "verbosity": 0
        }
        bst = xgb.train(params, dtr, num_boost_round=120)
        lp1_tr = bst.predict(dtr, output_margin=True)
        lp1_te = bst.predict(dte, output_margin=True)
    else:
        raise ValueError(model_type)

    tr2 = pd.DataFrame(X_tr_s, columns=cols)
    tr2["t_hip"], tr2["e2"] = T_tr, E2_tr
    fit2 = su.fit_cox(tr2, "t_hip", "e2", cols, ridge=1.0)
    lp2_tr = X_tr_s @ fit2["beta"]
    lp2_te = X_te_s @ fit2["beta"]

    lp1_te_c, preds = cause_specific_cif_predict(T_tr, S_tr, lp1_tr, lp1_te, lp2_tr, lp2_te, horizons=(3.0, 5.0, 6.0))
    return lp1_te_c, preds

def compute_dca_cr(T, S, p6, pt):
    """Competing-risk DCA Net Benefit per 1,000 screened using Aalen-Johansen CIF (Vickers et al.)."""
    ref = p6 >= pt
    p_ref = float(np.mean(ref))
    if np.sum(ref) >= 10:
        r_ref = aj_cif_at(T[ref], S[ref], 6.0)
        return (p_ref * r_ref - p_ref * (1.0 - r_ref) * (pt / (1.0 - pt))) * 1000.0
    return 0.0

def run_cv_eval(df_in, cols, group_col, model_type="cox", bootstrap_n=200):
    """Run grouped CV with competing-risk CIF absolute probabilities & province-clustered bootstrap CIs."""
    d = df_in.dropna(subset=["t_hip", "s_hip", group_col, "province_cn"]).copy().reset_index(drop=True)
    groups = d[group_col].unique()
    oof_lp = np.full(len(d), np.nan)
    oof_p = {h: np.full(len(d), np.nan) for h in (3.0, 5.0, 6.0)}
    for g in groups:
        tr_idx = d[group_col] != g
        te_idx = d[group_col] == g
        if te_idx.sum() < 20 or (d.loc[tr_idx, "s_hip"] == 1).sum() < 15:
            continue
        lp, pr = fit_predict_fold(d.loc[tr_idx], d.loc[te_idx], cols, model_type=model_type)
        oof_lp[te_idx] = lp
        for h in (3.0, 5.0, 6.0):
            oof_p[h][te_idx] = pr[h]

    ok = ~np.isnan(oof_lp)
    T = d.loc[ok, "t_hip"].to_numpy(dtype=float)
    S = d.loc[ok, "s_hip"].to_numpy(dtype=int)
    E = (S == 1).astype(int)
    provs_ok = d.loc[ok, "province_cn"].to_numpy()
    lp = oof_lp[ok]
    p3, p5, p6 = oof_p[3.0][ok], oof_p[5.0][ok], oof_p[6.0][ok]

    c_idx = su.harrell_c(T, E, lp)
    auc3, _ = cr_ipcw_auc_and_brier(T, S, p3, 3.0)
    auc5, _ = cr_ipcw_auc_and_brier(T, S, p5, 5.0)
    auc6, brier6 = cr_ipcw_auc_and_brier(T, S, p6, 6.0)

    obs6 = aj_cif_at(T, S, 6.0)
    exp6 = float(np.mean(p6))
    oe6 = obs6 / exp6 if exp6 > 0 else np.nan
    cll_p6 = np.log(-np.log(np.clip(1.0 - p6, 1e-9, 1.0 - 1e-9)))
    fg_cal = su.fit_fine_gray(pd.DataFrame({"T": T, "S": S, "cll": cll_p6}), "T", "S", ["cll"])
    cal_slope = float(fg_cal["beta"][0])

    # Province-clustered bootstrap for single-model C-index & CR-AUC6 95% CIs
    uniq_p = sorted(np.unique(provs_ok).tolist())
    p_indices = {p: np.where(provs_ok == p)[0] for p in uniq_p}
    rng = np.random.default_rng(42)
    c_boots, a6_boots = [], []
    for _ in range(bootstrap_n):
        sampled_p = rng.choice(uniq_p, size=len(uniq_p), replace=True)
        idx = np.concatenate([p_indices[p] for p in sampled_p])
        if np.sum(E[idx]) >= 5:
            c_boots.append(su.harrell_c(T[idx], E[idx], lp[idx]))
            a6_b, _ = cr_ipcw_auc_and_brier(T[idx], S[idx], p6[idx], 6.0)
            a6_boots.append(a6_b)
    c_lo, c_hi = np.nanpercentile(c_boots, [2.5, 97.5])
    a6_lo, a6_hi = np.nanpercentile(a6_boots, [2.5, 97.5])

    ref_util = {}
    for pct in (10, 15, 20):
        thr = float(np.percentile(p6, 100 - pct))
        ref = p6 >= thr
        p_ref = float(np.mean(ref))
        ppv = aj_cif_at(T[ref], S[ref], 6.0)
        sens = (p_ref * ppv) / obs6 if obs6 > 0 else np.nan
        nnr = 1.0 / ppv if ppv > 0 else np.nan
        ref_util[pct] = (thr, sens, ppv, nnr)

    dca_nb, dca_all = {}, {}
    for pt in [0.02, 0.03, 0.04, 0.05, 0.06]:
        dca_nb[pt] = compute_dca_cr(T, S, p6, pt)
        dca_all[pt] = (obs6 - (1.0 - obs6) * (pt / (1.0 - pt))) * 1000.0

    return {
        "N": int(n_obs := len(T)), "Events": int(E.sum()), "Deaths": int(np.sum(S == 2)),
        "C": c_idx, "C_lo": c_lo, "C_hi": c_hi,
        "AUC3": auc3, "AUC5": auc5, "AUC6": auc6, "AUC6_lo": a6_lo, "AUC6_hi": a6_hi,
        "Brier6": brier6, "Obs6": obs6, "Exp6": exp6, "OE6": oe6, "CalSlope": cal_slope,
        "RefUtil": ref_util, "DCA_NB": dca_nb, "DCA_All": dca_all,
        "T": T, "S": S, "E": E, "p6": p6, "lp": lp
    }

def run_province_refit_bootstrap_deltas(df_in, model_specs, n_boot=100):
    """TRUE Province-Clustered Out-of-Bag Refitting Bootstrap (accounts for BOTH model refitting
    variability AND geographic province clustering across all 28 provinces!).
    In each replicate b: sample 28 provinces with replacement (in-bag training), refit ALL models
    from scratch inside in-bag, and evaluate paired deltas on strictly out-of-bag provinces.
    """
    d = df_in.dropna(subset=["t_hip", "s_hip", "province_cn"]).copy().reset_index(drop=True)
    uniq_p = sorted(d["province_cn"].unique().tolist())
    p_dfs = {p: d[d["province_cn"] == p] for p in uniq_p}
    rng = np.random.default_rng(42)

    m0_name = model_specs[0][0]
    deltas = {mlbl: {"C": [], "AUC6": [], "DCA4": [], "DCA5": []} for mlbl, _, _ in model_specs[1:]}

    for b in range(n_boot):
        sampled_p = rng.choice(uniq_p, size=len(uniq_p), replace=True)
        in_set = set(sampled_p.tolist())
        oob_p = [p for p in uniq_p if p not in in_set]
        if len(oob_p) < 3:
            continue
        tr_df = pd.concat([p_dfs[p] for p in sampled_p], ignore_index=True)
        te_df = pd.concat([p_dfs[p] for p in oob_p], ignore_index=True)
        if (tr_df["s_hip"] == 1).sum() < 25 or (te_df["s_hip"] == 1).sum() < 15:
            continue

        T_te = te_df["t_hip"].to_numpy(dtype=float)
        S_te = te_df["s_hip"].to_numpy(dtype=int)
        E_te = (S_te == 1).astype(int)

        b_metrics = {}
        for mlbl, cols, mtype in model_specs:
            lp_te, pr_te = fit_predict_fold(tr_df, te_df, cols, model_type=mtype)
            p6_te = pr_te[6.0]
            c_v = su.harrell_c(T_te, E_te, lp_te)
            a6_v, _ = cr_ipcw_auc_and_brier(T_te, S_te, p6_te, 6.0)
            d4_v = compute_dca_cr(T_te, S_te, p6_te, 0.04)
            d5_v = compute_dca_cr(T_te, S_te, p6_te, 0.05)
            b_metrics[mlbl] = (c_v, a6_v, d4_v, d5_v)

        c0, a0, d40, d50 = b_metrics[m0_name]
        for mlbl, _, _ in model_specs[1:]:
            ck, ak, d4k, d5k = b_metrics[mlbl]
            deltas[mlbl]["C"].append(ck - c0)
            deltas[mlbl]["AUC6"].append(ak - a0)
            deltas[mlbl]["DCA4"].append(d4k - d40)
            deltas[mlbl]["DCA5"].append(d5k - d50)

    out = {}
    for mlbl, md in deltas.items():
        res_m = {}
        for k, vals in md.items():
            arr = np.array(vals, dtype=float)
            res_m[k] = (float(np.nanmean(arr)), float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5)), int(np.sum(~np.isnan(arr))))
        out[mlbl] = res_m
    return out

def main():
    su.set_pub_style()
    df_main = pd.read_csv(PROJ / "data" / "cohort_strict_main.csv")
    df_sv = pd.read_csv(PROJ / "data" / "cohort_single_visit.csv")

    for d_ in (df_main, df_sv):
        d_["both_flag"] = ((d_["hl_pos"] == 1) & (d_["psarc3"] == 1)).astype(float)
        d_.loc[d_["hl_pos"].isna() | d_["psarc3"].isna(), "both_flag"] = np.nan
        provs = sorted(d_["province_cn"].dropna().unique().tolist())
        p2f = {p: f"Fold_{i % 5}" for i, p in enumerate(provs)}
        d_["prov_fold"] = d_["province_cn"].map(p2f)

    print("=== Step 5: Competing-Risk TRIPOD IECV Prediction, Province-Cluster Refit Bootstrap & Exploratory ML ===")
    s4_rows = []
    delta_rows = []
    store_main = {}

    eval_specs = [
        ("Strict Primary (Age ≥60)", df_main, M0_ALL, "prov_fold", "5-Fold Province CV", True, True),
        ("Strict Primary (Age ≥60)", df_main, M0_ALL, "region", "3-Region IECV (E/C/W)", True, False),
        ("Strict Primary (Age ≥65)", df_main[df_main["age15"] >= 65].copy(), M0_ALL, "prov_fold", "5-Fold Province CV", True, True),
        ("Strict Primary (Rural ≥60)", df_main[df_main["rural"] == 1].copy(), M0_RUR, "prov_fold", "5-Fold Province CV", True, True),
        ("Single-Visit Big Cohort (Age ≥60)", df_sv, M0_ALL, "prov_fold", "5-Fold Province CV", False, True),
    ]

    for cname, sub, m0_c, gcol, val_lbl, has_m2, do_refit_boot in eval_specs:
        model_list = [
            ("Model A: Clinical Base (Cox-CIF)", m0_c, "cox"),
            ("Model B: Single-Visit (+Grip/Chair, Cox-CIF)", m0_c + M1_ADD, "cox"),
        ]
        if has_m2:
            model_list.append(("Model C: +Height Loss (Cox-CIF)", m0_c + M1_ADD + M2_ADD, "cox"))
            if cname == "Strict Primary (Age ≥60)" and val_lbl == "5-Fold Province CV":
                model_list.extend([
                    ("Model C: +Height Loss (Ridge-Cox-CIF)", m0_c + M1_ADD + M2_ADD, "ridge_cox"),
                    ("Model C: +Height Loss (Elastic-Net-Cox-CIF, l1=0.5)", m0_c + M1_ADD + M2_ADD, "enet_cox"),
                    ("Model C: +Height Loss (XGBoost-Cox-CIF, Exploratory)", m0_c + M1_ADD + M2_ADD, "xgb_cox"),
                ])

        for mlbl, cols, mtype in model_list:
            res = run_cv_eval(sub, cols, gcol, model_type=mtype, bootstrap_n=200)
            if cname == "Strict Primary (Age ≥60)" and val_lbl == "5-Fold Province CV":
                store_main[mlbl] = res
            u15, u20 = res["RefUtil"][15], res["RefUtil"][20]
            row = {
                "Cohort": cname, "Validation": val_lbl, "Model": mlbl,
                "N": res["N"], "HipFx": res["Events"],
                "C-index (95% CI)": f"{res['C']:.3f} ({res['C_lo']:.3f}–{res['C_hi']:.3f})",
                "5-yr CR-AUC": f"{res['AUC5']:.3f}",
                "6-yr CR-AUC (95% CI)": f"{res['AUC6']:.3f} ({res['AUC6_lo']:.3f}–{res['AUC6_hi']:.3f})",
                "6-yr CR-Brier": f"{res['Brier6']:.4f}",
                "FG Cal Slope": f"{res['CalSlope']:.2f}",
                "CR O/E (6y)": f"{res['OE6']:.2f}",
                "Top 15% Capture / CR-PPV": f"{u15[1]*100:.1f}% / {u15[2]*100:.2f}%",
                "Top 20% Capture / CR-PPV": f"{u20[1]*100:.1f}% / {u20[2]*100:.2f}%",
                "CR-DCA NB@3% (/1000)": f"{res['DCA_NB'][0.03]:.2f}",
                "CR-DCA NB@4% (/1000)": f"{res['DCA_NB'][0.04]:.2f}",
                "CR-DCA NB@5% (/1000)": f"{res['DCA_NB'][0.05]:.2f}",
            }
            s4_rows.append(row)
            print(f"  [{cname:28s} | {val_lbl:20s} | {mlbl:52s}] C={res['C']:.3f}, CR-AUC6={res['AUC6']:.3f}, Slope={res['CalSlope']:.2f}, OE={res['OE6']:.2f}, CR-DCA@4%={res['DCA_NB'][0.04]:.2f}, @5%={res['DCA_NB'][0.05]:.2f}")

        # TRUE Province-Clustered Out-of-Bag Refitting Bootstrap (100 replicates)
        if do_refit_boot:
            refit_specs = [m for m in model_list if m[2] in ("cox", "enet_cox")]
            rb = run_province_refit_bootstrap_deltas(sub, refit_specs, n_boot=100)
            for mlbl, md in rb.items():
                c_m, c_lo, c_hi, n_ok = md["C"]
                a_m, a_lo, a_hi, _ = md["AUC6"]
                d4_m, d4_lo, d4_hi, _ = md["DCA4"]
                d5_m, d5_lo, d5_hi, _ = md["DCA5"]
                delta_rows.append({
                    "Cohort": cname,
                    "Method": f"Province-Cluster OOB Refit Resampling (B={n_ok})",
                    "Comparison (vs Model A)": mlbl,
                    "Mean Delta C-index (95% Resampling Interval)": f"{c_m:+.3f} ({c_lo:+.3f} to {c_hi:+.3f})",
                    "Mean Delta 6-yr CR-AUC (95% Resampling Interval)": f"{a_m:+.3f} ({a_lo:+.3f} to {a_hi:+.3f})",
                    "Mean Delta CR-DCA@4% (/1000, 95% Resampling Interval)": f"{d4_m:+.2f} ({d4_lo:+.2f} to {d4_hi:+.2f})",
                    "Mean Delta CR-DCA@5% (/1000, 95% Resampling Interval)": f"{d5_m:+.2f} ({d5_lo:+.2f} to {d5_hi:+.2f})",
                })

    pd.DataFrame(s4_rows).to_csv(PROJ / "tables" / "TableS4_Prediction_IECV_and_ML.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(delta_rows).to_csv(PROJ / "tables" / "TableS4b_Model_Delta_Uncertainty.csv", index=False, encoding="utf-8-sig")
    print("\n  === Province-Clustered OOB Refitting Bootstrap Delta 95% CIs ===")
    print(pd.DataFrame(delta_rows).to_string(index=False))

    # ------------------------------------------------------------------
    # Fit Full-Cohort Exploratory XGBoost-Cox for SHAP Visualization (Figure 5D)
    # ------------------------------------------------------------------
    xgb_cols = M0_ALL + M1_ADD + M2_ADD
    pretty_names = {
        "age15": "Age (years)", "female": "Female sex", "rural": "Rural residence",
        "bmi15": "BMI (kg/m²)", "base_ht_cm": "Baseline height (cm)", "comorb": "Comorbidities count",
        "arth15": "Arthritis", "prior_fall15": "Prior fall (2015)", "back_waist_pain15": "Back/waist pain",
        "poor_vision15": "Poor distance vision", "smoke": "Current smoker", "drink": "Alcohol drinker",
        "grip3": "Handgrip strength (kg)", "chair3": "5-chair stand time (s)",
        "psarc3": "AWGS 2019 Possible Sarcopenia", "hl_pos": "Height loss ≥0.5 cm/yr",
        "both_flag": "Both (HL + PS)"
    }
    d_sh = df_main.dropna(subset=["t_hip", "s_hip"]).copy()
    imp_s = SimpleImputer(strategy="median")
    X_sh = pd.DataFrame(imp_s.fit_transform(d_sh[xgb_cols]), columns=[pretty_names[c] for c in xgb_cols])
    y_sh = np.where(d_sh["s_hip"] == 1, d_sh["t_hip"], -d_sh["t_hip"])
    bst_full = xgb.train({
        "objective": "survival:cox", "eval_metric": "cox-nloglik",
        "max_depth": 2, "learning_rate": 0.03, "subsample": 0.75,
        "colsample_bytree": 0.75, "min_child_weight": 15,
        "reg_lambda": 5.0, "reg_alpha": 1.0, "seed": 42, "verbosity": 0
    }, xgb.DMatrix(X_sh, label=y_sh), num_boost_round=120)
    shap_vals = shap.TreeExplainer(bst_full).shap_values(X_sh)

    # ------------------------------------------------------------------
    # Figure 5: 4-Panel Competing-Risk ROC, Calibration, DCA & Exploratory SHAP
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2))
    m_colors = {
        "Model A: Clinical Base (Cox-CIF)": ("#7F8C8D", "--", "Model A: Clinical Base"),
        "Model B: Single-Visit (+Grip/Chair, Cox-CIF)": ("#2B5C8F", "-.", "Model B: Single-Visit (+Grip/Chair)"),
        "Model C: +Height Loss (Elastic-Net-Cox-CIF, l1=0.5)": ("#C0392B", "-", "Model C: +Height Loss (Elastic-Net-Cox)"),
        "Model C: +Height Loss (XGBoost-Cox-CIF, Exploratory)": ("#009E73", ":", "Model C: XGBoost-Cox (Exploratory)"),
    }

    # Panel A: 6-Year Competing-Risk IPCW ROC Curves
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], color="#CBD5E0", ls="--", lw=1.0)
    for k, (col, ls, short_l) in m_colors.items():
        r = store_main[k]
        fpr, tpr = cr_ipcw_roc_curve(r["T"], r["S"], r["p6"], 6.0)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2.1, label=f"{short_l} (6-yr AUC = {r['AUC6']:.3f})")
    ax.set_xlabel("1 − Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title("A. 6-Year Competing-Risk ROC (5-Fold Province CV)", loc="left", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(ls=":", alpha=0.4)

    # Panel B: 6-Year Competing-Risk Calibration Plot (Aalen-Johansen CIF)
    ax = axes[0, 1]
    ax.plot([0, 0.09], [0, 0.09], color="#718096", ls="--", lw=1.1, label="Perfect Calibration")
    for k in ["Model A: Clinical Base (Cox-CIF)", "Model B: Single-Visit (+Grip/Chair, Cox-CIF)", "Model C: +Height Loss (Elastic-Net-Cox-CIF, l1=0.5)"]:
        col, ls, short_l = m_colors[k]
        r = store_main[k]
        bins = pd.qcut(r["p6"], q=8, duplicates="drop")
        pred_m, obs_m = [], []
        for b in bins.categories:
            mask = np.asarray(bins == b)
            pred_m.append(float(np.mean(r["p6"][mask])))
            obs_m.append(aj_cif_at(r["T"][mask], r["S"][mask], 6.0))
        ax.plot(pred_m, obs_m, marker="o", markersize=5.2, color=col, ls=ls, lw=1.8, label=f"{short_l} (Fine–Gray slope = {r['CalSlope']:.2f})")
    ax.set_xlim(0, 0.085); ax.set_ylim(0, 0.085)
    ax.set_xlabel("Predicted 6-Year Hip Fracture CIF (Cause-Specific)")
    ax.set_ylabel("Observed 6-Year Hip Fracture CIF (Aalen–Johansen)")
    ax.set_title("B. 6-Year Competing-Risk Calibration (5-Fold Province CV)", loc="left", fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(ls=":", alpha=0.4)

    # Panel C: Competing-Risk Decision Curve Analysis (Pre-specified 2%-6% 6-yr risk thresholds)
    ax = axes[1, 0]
    pts = np.linspace(0.015, 0.065, 26)
    r0 = store_main["Model A: Clinical Base (Cox-CIF)"]
    obs_all = r0["Obs6"]
    nb_all_curve = [(obs_all - (1.0 - obs_all) * (pt / (1.0 - pt))) * 1000.0 for pt in pts]
    ax.plot(pts * 100, nb_all_curve, color="#A0AEC0", ls="--", lw=1.2, label="Refer All")
    ax.axhline(0, color="#2D3748", ls="-", lw=1.0, label="Refer None")
    for k in m_colors.keys():
        col, ls, short_l = m_colors[k]
        r = store_main[k]
        nbs = [compute_dca_cr(r["T"], r["S"], r["p6"], pt) for pt in pts]
        ax.plot(pts * 100, nbs, color=col, ls=ls, lw=2.0, label=short_l)
    ax.set_xlim(1.5, 6.5)
    ax.set_ylim(-2.5, 11.0)
    ax.set_xlabel("6-Year Hip Fracture Risk Threshold for Referral (%)")
    ax.set_ylabel("Competing-Risk Net Benefit per 1,000 Screened")
    ax.set_title("C. Competing-Risk Decision Curve Analysis (2%–6% Range)", loc="left", fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(ls=":", alpha=0.4)

    # Panel D: Exploratory SHAP Mean |SHAP| + Directionality Bar Plot
    ax = axes[1, 1]
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)[::-1][:10][::-1]
    feat_names = list(X_sh.columns)
    vals_top = mean_abs[order]
    names_top = [feat_names[i] for i in order]
    bar_cols = ["#C0392B" if np.corrcoef(X_sh.iloc[:, i], shap_vals[:, i])[0, 1] >= 0 else "#2B5C8F" for i in order]
    ax.barh(range(len(order)), vals_top, color=bar_cols, alpha=0.85, edgecolor="white")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(names_top, fontsize=8.8)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Cause-Specific Log-Hazard)")
    ax.set_title("D. Exploratory XGBoost–Cox Feature Importance (SHAP)", loc="left", fontsize=10.8, fontweight="bold")
    ax.grid(axis="x", ls=":", alpha=0.4)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#C0392B", alpha=0.85, label="Higher value → Higher fracture hazard"),
        Patch(facecolor="#2B5C8F", alpha=0.85, label="Higher value → Lower fracture hazard"),
    ], loc="lower right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(PROJ / "figures" / "Figure5_Prediction_IECV_and_SHAP.png", bbox_inches="tight", dpi=600)
    fig.savefig(PROJ / "figures" / "Figure5_Prediction_IECV_and_SHAP.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved Table S4, Table S4b, and Competing-Risk Figure 5.")

    # ------------------------------------------------------------------
    # Supplementary Figure S2: Exploratory Unsupervised K-Means Clustering (Baseline Features Only)
    # ------------------------------------------------------------------
    cl_cols = ["hl_rate_cmyr", "grip3", "chair3", "bmi15"]
    d_cl = df_main.dropna(subset=cl_cols + ["t_hip", "s_hip", "age15", "female"]).copy()
    d_cl["grip_z"] = d_cl.groupby("female")["grip3"].transform(lambda s: (s - s.mean()) / s.std())
    X_cl = StandardScaler().fit_transform(d_cl[["hl_rate_cmyr", "grip_z", "chair3", "bmi15"]])
    km = KMeans(n_clusters=3, random_state=42, n_init=20)
    d_cl["cluster_raw"] = km.fit_predict(X_cl)

    cent = d_cl.groupby("cluster_raw").agg(chair=("chair3", "mean"), hl=("hl_rate_cmyr", "mean"), bmi=("bmi15", "mean"))
    c_slow = int(cent["chair"].idxmax())
    rem = [c for c in cent.index if c != c_slow]
    rem_sorted = sorted(rem, key=lambda c: cent.loc[c, "bmi"], reverse=True)
    order_map = {rem_sorted[0]: 0, rem_sorted[1]: 1, c_slow: 2}
    d_cl["cluster"] = d_cl["cluster_raw"].map(order_map)

    cl_names = {
        0: "Cluster A: Higher-BMI / Fast Chair-Stand",
        1: "Cluster B: Lower-BMI / Fast Chair-Stand",
        2: "Cluster C: Slow Chair-Stand & Greater Height Loss"
    }
    cl_colors = {0: "#2B5C8F", 1: "#E69F00", 2: "#C0392B"}
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    cl_stats = []
    for c_id in [0, 1, 2]:
        sg = d_cl[d_cl["cluster"] == c_id]
        ts, cifs = su.aalen_johansen_cif(sg["t_hip"].to_numpy(), sg["s_hip"].to_numpy())
        fx_n = int((sg["s_hip"] == 1).sum())
        fx_pct = fx_n / len(sg) * 100.0
        cl_stats.append((cl_names[c_id], len(sg), fx_n, fx_pct, sg["hl_rate_cmyr"].mean(), sg["chair3"].mean(), sg["bmi15"].mean()))
        desc = f"{cl_names[c_id]} (n={len(sg):,}, Fx={fx_n} [{fx_pct:.2f}%], HL={sg['hl_rate_cmyr'].mean():.2f}, Chair={sg['chair3'].mean():.1f}s, BMI={sg['bmi15'].mean():.1f})"
        print(f"    {desc}")
        ax.step(ts, cifs * 100.0, where="post", color=cl_colors[c_id], lw=(2.4 if c_id == 2 else 1.8), label=desc)
    ax.set_xlim(0, 8.2); ax.set_ylim(0, 6.2)
    ax.set_xlabel("Follow-up Time Since 2015 Landmark Baseline (Years)")
    ax.set_ylabel("Cumulative Incidence of Hip Fracture (%)")
    ax.set_title("Supplementary Figure S2. Exploratory Unsupervised K-Means Phenotypes (Baseline Features Only)", loc="left", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(axis="y", ls=":", alpha=0.4)
    fig.savefig(PROJ / "figures" / "FigureS2_Unsupervised_Clusters_CIF.png", bbox_inches="tight", dpi=600)
    fig.savefig(PROJ / "figures" / "FigureS2_Unsupervised_Clusters_CIF.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"    Descriptive incidence ratios: Cluster C / Cluster A = {cl_stats[2][3]/cl_stats[0][3]:.2f}x; Cluster C / Cluster B = {cl_stats[2][3]/cl_stats[1][3]:.2f}x")
    print("  Saved Exploratory Figure S2.")
    print("=== Step 5 Complete! ===")

if __name__ == "__main__":
    main()
