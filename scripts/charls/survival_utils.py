from __future__ import annotations
"""Shared statistical survival, competing-risk, interaction, and plotting utilities
for the CHARLS 2011-2023 Osteosarcopenia & Hip Fracture Study.
"""
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Nature/JAMA colorblind-safe palette for the 4 exposure groups
PALETTE_4 = {
    0: "#2B5C8F",  # Neither (Deep Blue)
    1: "#E69F00",  # Height Loss only (Amber)
    2: "#009E73",  # Possible Sarcopenia only (Teal)
    3: "#C0392B",  # Both (Crimson Red)
}
LABELS_4 = {
    0: "Neither (Reference)",
    1: "Height Loss Only",
    2: "Possible Sarcopenia Only",
    3: "Both (Height Loss + Possible Sarcopenia)",
}

def set_pub_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(abs(z) / math.sqrt(2.0))

def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 0.0001:
        return "<0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"

def fmt_hr(hr: float, lo: float, hi: float) -> str:
    return f"{hr:.2f} ({lo:.2f}–{hi:.2f})"

# ------------------------------------------------------------------
# Exact Breslow Cox PH regression (with optional weights + L2 ridge)
# ------------------------------------------------------------------
def fit_cox(df: pd.DataFrame, time_col: str, event_col: str, x_cols: list[str],
            weights_col: str | None = None, cluster_col: str | None = None, ridge: float = 0.0):
    cols = [time_col, event_col] + x_cols
    if weights_col:
        cols.append(weights_col)
    if cluster_col and cluster_col not in cols:
        cols.append(cluster_col)
    d = df[cols].dropna().copy()
    d = d[d[time_col] > 0].sort_values(time_col, ascending=False).reset_index(drop=True)
    T = d[time_col].to_numpy(dtype=float)
    E = d[event_col].to_numpy(dtype=float)
    W = d[weights_col].to_numpy(dtype=float) if weights_col else np.ones(len(d), dtype=float)
    if weights_col:
        W = W / np.mean(W)
    X_raw = d[x_cols].to_numpy(dtype=float)
    mu = X_raw.mean(axis=0)
    sd = X_raw.std(axis=0)
    sd[sd == 0] = 1.0
    X = (X_raw - mu) / sd
    n, p = X.shape
    beta = np.zeros(p)

    change = np.r_[T[:-1] != T[1:], True]
    last_idx = np.where(change)[0]
    r_idx = last_idx[np.cumsum(np.r_[0, change[:-1].astype(int)])]
    ev = E == 1

    for _ in range(40):
        eta = np.clip(X @ beta, -30, 30)
        w = W * np.exp(eta)
        S0 = np.cumsum(w)
        S1 = np.cumsum(X * w[:, None], axis=0)
        S0_e, S1_e = S0[r_idx], S1[r_idx]
        grad = (W[ev, None] * (X[ev] - S1_e[ev] / S0_e[ev, None])).sum(axis=0) - ridge * beta
        S2 = np.cumsum((X[:, :, None] * X[:, None, :]) * w[:, None, None], axis=0)
        mu_e = S1_e[ev] / S0_e[ev, None]
        H = -(W[ev, None, None] * (S2[r_idx][ev] / S0_e[ev, None, None] - mu_e[:, :, None] * mu_e[:, None, :])).sum(axis=0) - ridge * np.eye(p)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H - 1e-6 * np.eye(p), grad, rcond=None)[0]
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            break

    # Log-likelihood at converged beta
    eta = np.clip(X @ beta, -30, 30)
    w = W * np.exp(eta)
    S0_e = np.cumsum(w)[r_idx]
    ll = float((W[ev] * (eta[ev] - np.log(S0_e[ev]))).sum())

    # Exact Lin-Wei (1989) Score-Residual Sandwich Variance (with optional PSU clustering)
    inv_H = np.linalg.inv(-H)
    if weights_col or cluster_col:
        S1_e = np.cumsum(X * w[:, None], axis=0)[r_idx]
        mu_e_all = S1_e / S0_e[:, None]
        # Reverse cumulative Breslow baseline hazard sums for T_k <= T_i (T is sorted descending)
        dH0 = np.where(ev, W / S0_e, 0.0)
        dH0_xbar = dH0[:, None] * mu_e_all
        # First index of each tie block in descending T so T_k <= T_i <=> k >= first_idx[i]
        start_change = np.r_[True, T[1:] != T[:-1]]
        first_idx_vals = np.where(start_change)[0]
        first_idx = first_idx_vals[np.cumsum(start_change.astype(int)) - 1]
        H0_rev = np.cumsum(dH0[::-1])[::-1]
        H0x_rev = np.cumsum(dH0_xbar[::-1], axis=0)[::-1]
        H0_i = H0_rev[first_idx]
        H0x_i = H0x_rev[first_idx]
        # Full Lin-Wei score residual: event term minus risk-set cumulative hazard term
        U = (W * E)[:, None] * (X - mu_e_all) - w[:, None] * (X * H0_i[:, None] - H0x_i)
        if ridge == 0.0:
            assert np.max(np.abs(U.sum(axis=0))) < 1e-4, f"Lin-Wei score sum mismatch: {np.max(np.abs(U.sum(axis=0)))}"
        if cluster_col:
            c_codes, _ = pd.factorize(d[cluster_col])
            n_cl = int(c_codes.max()) + 1
            U_cl = np.zeros((n_cl, p))
            np.add.at(U_cl, c_codes, U)
            dof_adj = n_cl / max(1, n_cl - 1)
            meat = dof_adj * (U_cl.T @ U_cl)
        else:
            meat = U.T @ U
        cov_std = inv_H @ meat @ inv_H
    else:
        cov_std = inv_H

    scale = np.diag(1.0 / sd)
    cov_orig = scale @ cov_std @ scale
    beta_orig = beta / sd
    se_orig = np.sqrt(np.maximum(0.0, np.diag(cov_orig)))
    res = {}
    for i, c in enumerate(x_cols):
        b, se = float(beta_orig[i]), float(se_orig[i])
        pv = 2.0 * norm_sf(b / se) if se > 0 else 1.0
        res[c] = (math.exp(b), math.exp(b - 1.96 * se), math.exp(b + 1.96 * se), pv, b, se)
    return {
        "n": n, "events": int(E.sum()), "person_years": float(T.sum()),
        "res": res, "beta": beta_orig, "cov": cov_orig, "ll": ll,
        "mu": mu, "sd": sd
    }

# ------------------------------------------------------------------
# Schoenfeld Residual Correlation Test for Proportional Hazards
# ------------------------------------------------------------------
def schoenfeld_ph_test(df: pd.DataFrame, time_col: str, event_col: str, x_cols: list[str], beta: np.ndarray):
    d = df[[time_col, event_col] + x_cols].dropna().copy()
    d = d[d[time_col] > 0].sort_values(time_col, ascending=False).reset_index(drop=True)
    T = d[time_col].to_numpy(dtype=float)
    E = d[event_col].to_numpy(dtype=float)
    X = d[x_cols].to_numpy(dtype=float)
    w = np.exp(np.clip(X @ beta, -30, 30))
    change = np.r_[T[:-1] != T[1:], True]
    r_idx = np.where(change)[0][np.cumsum(np.r_[0, change[:-1].astype(int)])]
    S0_e = np.cumsum(w)[r_idx]
    S1_e = np.cumsum(X * w[:, None], axis=0)[r_idx]
    ev = E == 1
    resid = X[ev] - S1_e[ev] / S0_e[ev, None]
    t_ev = T[ev]
    # Rank of event time (Kaplan-Meier/rank transform standard in cox.zph)
    ranks = pd.Series(t_ev).rank().to_numpy(dtype=float)
    ranks = (ranks - ranks.mean()) / ranks.std()
    pvals = {}
    m_ev = len(t_ev)
    for j, col in enumerate(x_cols):
        r = np.corrcoef(ranks, resid[:, j])[0, 1]
        if np.isnan(r):
            pvals[col] = 1.0
        else:
            z = r * math.sqrt(m_ev - 1)
            pvals[col] = 2.0 * norm_sf(z)
    return pvals

# ------------------------------------------------------------------
# Exact IPCW Fine-Gray Competing Risk Model (status: 0=cens, 1=primary, 2=competing)
# with Exact Fine & Gray (1999, JASA Sec. 4) Sandwich Variance (eta_i + psi_i)
# ------------------------------------------------------------------
def fit_fine_gray(df: pd.DataFrame, time_col: str, status_col: str, x_cols: list[str]):
    d = df[[time_col, status_col] + x_cols].dropna().copy()
    d = d[d[time_col] > 0].reset_index(drop=True)
    T = d[time_col].to_numpy(dtype=float)
    S = d[status_col].to_numpy(dtype=int)
    X_raw = d[x_cols].to_numpy(dtype=float)
    mu = X_raw.mean(axis=0)
    sd = X_raw.std(axis=0)
    sd[sd == 0] = 1.0
    X = (X_raw - mu) / sd
    n, p = X.shape

    # Left-continuous Kaplan-Meier censoring survival G(t-) matching cmprsk::crr & Stata stcrreg
    uniq_t = np.sort(np.unique(T))
    G_minus_map = {}
    g_cur = 1.0
    for t in uniq_t:
        G_minus_map[t] = max(g_cur, 1e-6)
        ar = np.sum(T >= t)
        cs = np.sum((T == t) & (S == 0))
        if ar > 0:
            g_cur *= (1.0 - cs / ar)
    def get_Gm(tv):
        idx = np.searchsorted(uniq_t, tv, side="left")
        if idx < len(uniq_t) and uniq_t[idx] == tv:
            return G_minus_map[uniq_t[idx]]
        return G_minus_map[uniq_t[idx]] if idx < len(uniq_t) else max(g_cur, 1e-6)

    Gm_T = np.array([get_Gm(t) for t in T])
    ev_times = np.sort(np.unique(T[S == 1]))
    beta = np.zeros(p)

    for _ in range(40):
        exp_eta = np.exp(np.clip(X @ beta, -25, 25))
        grad = np.zeros(p)
        H = np.zeros((p, p))
        for tj in ev_times:
            at_tj = np.where((S == 1) & (T == tj))[0]
            w_risk = np.zeros(n)
            w_risk[T >= tj] = 1.0
            cb = (S == 2) & (T < tj)
            if np.any(cb):
                w_risk[cb] = get_Gm(tj) / Gm_T[cb]
            wt = w_risk * exp_eta
            S0 = wt.sum()
            mu_j = (X * wt[:, None]).sum(axis=0) / S0
            cov_j = ((X * wt[:, None]).T @ X) / S0 - np.outer(mu_j, mu_j)
            grad += (X[at_tj] - mu_j).sum(axis=0)
            H -= len(at_tj) * cov_j
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H - 1e-6 * np.eye(p), grad, rcond=None)[0]
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            break

    # Exact Fine & Gray (1999) Section 4 Sandwich Variance: V = H^{-1} [sum_i (eta_i + psi_i)(eta_i + psi_i)^T] H^{-1}
    exp_eta = np.exp(np.clip(X @ beta, -25, 25))
    H = np.zeros((p, p))
    eta_mat = np.zeros((n, p))
    # Pre-store competing-risk score pieces for IPCW censoring influence psi_i
    comp_idx = np.where(S == 2)[0]
    T_comp = T[comp_idx]
    cens_times = np.sort(np.unique(T[S == 0]))
    q_cens = np.zeros((len(cens_times), p))

    for tj in ev_times:
        at_tj = np.where((S == 1) & (T == tj))[0]
        d_k = len(at_tj)
        w_risk = np.zeros(n)
        w_risk[T >= tj] = 1.0
        cb = (S == 2) & (T < tj)
        if np.any(cb):
            w_risk[cb] = get_Gm(tj) / Gm_T[cb]
        wt = w_risk * exp_eta
        S0 = wt.sum()
        mu_j = (X * wt[:, None]).sum(axis=0) / S0
        cov_j = ((X * wt[:, None]).T @ X) / S0 - np.outer(mu_j, mu_j)
        H -= d_k * cov_j

        # 1. Subdistribution score residual eta_i
        eta_mat[at_tj] += (X[at_tj] - mu_j)
        in_r = w_risk > 0
        eta_mat[in_r] -= (d_k / S0) * wt[in_r, None] * (X[in_r] - mu_j)

        # 2. Accumulate IPCW censoring influence kernel q(u) for all censoring times u < tj
        if len(cens_times) > 0 and np.any(cb):
            # Only censoring times u with T_j < u < tj affect G(tj-)/G(T_j-)
            c_sub = np.where(cens_times < tj)[0]
            if len(c_sub) > 0:
                cb_idx = np.where(cb)[0]
                # Contribution of each competing subject j to event time tj
                contrib_cb = (d_k / S0) * wt[cb_idx, None] * (X[cb_idx] - mu_j)  # (n_cb, p)
                T_cb = T[cb_idx]
                for ci in c_sub:
                    um = cens_times[ci]
                    m_lt = T_cb < um
                    if np.any(m_lt):
                        q_cens[ci] += contrib_cb[m_lt].sum(axis=0)

    assert np.max(np.abs(eta_mat.sum(axis=0))) < 1e-4, f"FG eta score sum mismatch: {np.max(np.abs(eta_mat.sum(axis=0)))}"

    # Compute psi_i = sum_{u_m} (q(u_m) / Y(u_m)) * dM_{C,i}(u_m)
    psi_mat = np.zeros((n, p))
    for ci, um in enumerate(cens_times):
        q_m = q_cens[ci]
        if not np.any(q_m):
            continue
        at_risk_m = T >= um
        Y_m = float(np.sum(at_risk_m))
        if Y_m <= 0:
            continue
        is_c_m = (T == um) & (S == 0)
        dC_m = float(np.sum(is_c_m))
        coef_m = q_m / Y_m
        psi_mat[is_c_m] += coef_m
        psi_mat[at_risk_m] -= (dC_m / Y_m) * coef_m

    assert np.max(np.abs(psi_mat.sum(axis=0))) < 1e-4, f"FG psi sum mismatch: {np.max(np.abs(psi_mat.sum(axis=0)))}"

    U_fg = eta_mat + psi_mat
    inv_H = np.linalg.inv(-H)
    cov_std = inv_H @ (U_fg.T @ U_fg) @ inv_H

    scale = np.diag(1.0 / sd)
    cov_orig = scale @ cov_std @ scale
    beta_orig = beta / sd
    se_orig = np.sqrt(np.maximum(0.0, np.diag(cov_orig)))
    res = {}
    for i, c in enumerate(x_cols):
        b, se = float(beta_orig[i]), float(se_orig[i])
        pv = 2.0 * norm_sf(b / se) if se > 0 else 1.0
        res[c] = (math.exp(b), math.exp(b - 1.96 * se), math.exp(b + 1.96 * se), pv, b, se)
    return {
        "n": n, "events": int((S == 1).sum()), "competing": int((S == 2).sum()),
        "res": res, "beta": beta_orig, "cov": cov_orig
    }

# ------------------------------------------------------------------
# Additive Interaction (RERI, AP, Synergy Index S) via Delta Method
# ------------------------------------------------------------------
def additive_interaction(beta: np.ndarray, cov: np.ndarray, i10: int, i01: int, i11: int):
    b10, b01, b11 = float(beta[i10]), float(beta[i01]), float(beta[i11])
    hr10, hr01, hr11 = math.exp(b10), math.exp(b01), math.exp(b11)
    sub_cov = cov[np.ix_([i10, i01, i11], [i10, i01, i11])]

    reri = hr11 - hr10 - hr01 + 1.0
    g_reri = np.array([-hr10, -hr01, hr11])
    se_reri = math.sqrt(max(0.0, float(g_reri @ sub_cov @ g_reri)))
    p_reri = 2.0 * norm_sf(reri / se_reri) if se_reri > 0 else 1.0

    ap = reri / hr11
    g_ap = np.array([-hr10 / hr11, -hr01 / hr11, (hr10 + hr01 - 1.0) / hr11])
    se_ap = math.sqrt(max(0.0, float(g_ap @ sub_cov @ g_ap)))
    p_ap = 2.0 * norm_sf(ap / se_ap) if se_ap > 0 else 1.0

    denom = (hr10 - 1.0) + (hr01 - 1.0)
    if (hr11 - 1.0) > 0 and denom > 0:
        S_val = (hr11 - 1.0) / denom
        g_logS = np.array([-hr10 / denom, -hr01 / denom, hr11 / (hr11 - 1.0)])
        se_logS = math.sqrt(max(0.0, float(g_logS @ sub_cov @ g_logS)))
        S_lo, S_hi = math.exp(math.log(S_val) - 1.96 * se_logS), math.exp(math.log(S_val) + 1.96 * se_logS)
    else:
        S_val, S_lo, S_hi = np.nan, np.nan, np.nan

    return {
        "RERI": reri, "RERI_lo": reri - 1.96 * se_reri, "RERI_hi": reri + 1.96 * se_reri, "RERI_p": p_reri,
        "AP": ap, "AP_lo": ap - 1.96 * se_ap, "AP_hi": ap + 1.96 * se_ap, "AP_p": p_ap,
        "S": S_val, "S_lo": S_lo, "S_hi": S_hi,
    }

# ------------------------------------------------------------------
# Nonparametric Aalen-Johansen CIF (with competing events) & KM
# ------------------------------------------------------------------
def aalen_johansen_cif(T: np.ndarray, S: np.ndarray):
    """T: times, S: 0=censored, 1=primary event, 2=competing event."""
    uniq_t = np.sort(np.unique(T[(S == 1) | (S == 2)]))
    ts = [0.0]
    cifs = [0.0]
    surv_prev = 1.0
    cif_cur = 0.0
    for t in uniq_t:
        n_risk = np.sum(T >= t)
        if n_risk == 0:
            break
        d1 = np.sum((T == t) & (S == 1))
        d2 = np.sum((T == t) & (S == 2))
        cif_cur += surv_prev * (d1 / n_risk)
        surv_prev *= (1.0 - (d1 + d2) / n_risk)
        ts.append(float(t))
        cifs.append(float(cif_cur))
    max_t = float(np.max(T)) if len(T) else 8.0
    ts.append(max_t)
    cifs.append(cif_cur)
    return np.array(ts), np.array(cifs)

def km_cumulative_incidence(T: np.ndarray, E: np.ndarray):
    uniq_t = np.sort(np.unique(T[E == 1]))
    ts, cifs = [0.0], [0.0]
    surv = 1.0
    for t in uniq_t:
        n_risk = np.sum(T >= t)
        if n_risk == 0:
            break
        d = np.sum((T == t) & (E == 1))
        surv *= (1.0 - d / n_risk)
        ts.append(float(t))
        cifs.append(float(1.0 - surv))
    ts.append(float(np.max(T)) if len(T) else 8.0)
    cifs.append(float(1.0 - surv))
    return np.array(ts), np.array(cifs)

# ------------------------------------------------------------------
# Riley et al. (BMJ 2020) Prediction Model Sample Size & EPV Check
# ------------------------------------------------------------------
def riley_epv_check(n_obs: int, n_events: int, total_py: float, n_params: int,
                    horizon_yr: float = 6.0, anticipated_c: float = 0.68):
    epv = n_events / n_params if n_params > 0 else np.nan
    rate = n_events / total_py if total_py > 0 else 0.0
    mean_fu = total_py / n_obs if n_obs > 0 else 0.0
    # Approximate Cox-Snell R^2 from anticipated C-index (Riley 2020 / Royston)
    # R^2_CS_max = 1 - exp(2 * ln(L0) / n)
    prop_ev = n_events / n_obs if n_obs > 0 else 0.0
    # Conservative anticipated R^2_CS (~ 15% of max R^2_CS for low-incidence hip fracture, ~0.015-0.025)
    ln_L0 = n_events * math.log(max(prop_ev, 1e-6)) + (n_obs - n_events) * math.log(max(1.0 - prop_ev, 1e-6))
    r2_cs_max = 1.0 - math.exp(2.0 * ln_L0 / n_obs)
    r2_cs_target = 0.15 * r2_cs_max
    # Criterion (i): Shrinkage S >= 0.90 -> n_min_shrink = p / ((S - 1) * ln(1 - R^2_CS / S))
    S_req = 0.90
    denom_s = (S_req - 1.0) * math.log(max(1e-6, 1.0 - r2_cs_target / S_req))
    n_min_shrink = math.ceil(n_params / denom_s) if denom_s > 0 else np.nan
    # Actual expected shrinkage given observed n_obs:
    # S_est ≈ 1 - p / (n_obs * (-ln(1 - r2_cs_target)))
    lr_approx = -n_obs * math.log(max(1e-6, 1.0 - r2_cs_target))
    expected_shrinkage = max(0.0, 1.0 - n_params / lr_approx) if lr_approx > 0 else np.nan
    return {
        "N": n_obs, "Events": n_events, "Person_Years": round(total_py, 1),
        "Mean_FU_yr": round(mean_fu, 2), "Params_df": n_params,
        "EPV": round(epv, 2), "R2_CS_max": round(r2_cs_max, 4),
        "R2_CS_assumed_15pct": round(r2_cs_target, 4),
        "Riley_Min_N_for_S090": int(n_min_shrink) if not np.isnan(n_min_shrink) else None,
        "Expected_Shrinkage_S": round(expected_shrinkage, 3),
        "Meets_EPV_ge10": bool(epv >= 10.0),
        "Meets_Shrinkage_ge090": bool(expected_shrinkage >= 0.90),
    }

# ------------------------------------------------------------------
# Survival Discrimination & Calibration Metrics
# ------------------------------------------------------------------
def harrell_c(T: np.ndarray, E: np.ndarray, risk: np.ndarray) -> float:
    num, den = 0.0, 0.0
    for i in np.where(E == 1)[0]:
        comp = T > T[i]
        den += comp.sum()
        num += (risk[i] > risk[comp]).sum() + 0.5 * (risk[i] == risk[comp]).sum()
    return float(num / den) if den > 0 else np.nan

def ipcw_auc(T: np.ndarray, E: np.ndarray, risk: np.ndarray, tau: float) -> float:
    uniq_t = np.sort(np.unique(T))
    G_map, g = {}, 1.0
    for t in uniq_t:
        ar = np.sum(T >= t)
        cs = np.sum((T == t) & (E == 0))
        if ar > 0:
            g *= (1.0 - cs / ar)
        G_map[t] = max(g, 1e-4)
    def get_G(tv):
        idx = np.searchsorted(uniq_t, tv, side="right") - 1
        return G_map[uniq_t[idx]] if idx >= 0 else 1.0
    cases = np.where((E == 1) & (T <= tau))[0]
    ctrls = np.where(T > tau)[0]
    if len(cases) < 3 or len(ctrls) < 10:
        return np.nan
    w_cases = np.array([1.0 / get_G(T[i]) for i in cases])
    w_ctrl = 1.0 / get_G(tau)
    r_ctrl = risk[ctrls]
    num, den = 0.0, 0.0
    for k, i in enumerate(cases):
        wi = w_cases[k] * w_ctrl
        num += wi * (np.sum(risk[i] > r_ctrl) + 0.5 * np.sum(risk[i] == r_ctrl))
        den += wi * len(ctrls)
    return float(num / den) if den > 0 else np.nan

def ipcw_brier(T: np.ndarray, E: np.ndarray, p_hat: np.ndarray, tau: float) -> float:
    uniq_t = np.sort(np.unique(T))
    G_map, g = {}, 1.0
    for t in uniq_t:
        ar = np.sum(T >= t)
        cs = np.sum((T == t) & (E == 0))
        if ar > 0:
            g *= (1.0 - cs / ar)
        G_map[t] = max(g, 1e-4)
    def get_G(tv):
        idx = np.searchsorted(uniq_t, tv, side="right") - 1
        return G_map[uniq_t[idx]] if idx >= 0 else 1.0
    w = np.zeros(len(T))
    y = np.zeros(len(T))
    for i in range(len(T)):
        if E[i] == 1 and T[i] <= tau:
            y[i] = 1.0
            w[i] = 1.0 / get_G(T[i])
        elif T[i] > tau:
            y[i] = 0.0
            w[i] = 1.0 / get_G(tau)
    mask = w > 0
    return float(np.sum(w[mask] * (y[mask] - p_hat[mask]) ** 2) / len(T))

def km_risk_at(T: np.ndarray, E: np.ndarray, tau: float) -> float:
    uniq_t = np.sort(np.unique(T[T <= tau]))
    s = 1.0
    for t in uniq_t:
        ar = np.sum(T >= t)
        dt = np.sum((T == t) & (E == 1))
        if ar > 0:
            s *= (1.0 - dt / ar)
    return float(1.0 - s)
