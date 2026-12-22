from __future__ import annotations
from pathlib import Path
"""Step 1: Build reproducible ELSA (Waves 1-11, 2002-2024) external validation cohorts
strictly read-only from UKDA-5050-stata.

Primary ELSA Landmark (Wave 4, 2008-2009):
  - Exposure window: 4-year nurse-measured height loss (Wave 2 -> Wave 4) + Wave 4 EWGSOP2/AWGS possible sarcopenia
  - Follow-up: Waves 5-11 (2010-2024, up to ~16 years) + ONS-linked W4->W6 mortality
Co-Primary / Multi-Visit ELSA Landmark (Wave 6, 2012-2013):
  - Exposure window: Multi-visit OLS height loss across Waves 2, 4, 6 (>=2 valid heights) + Wave 6 possible sarcopenia
  - Follow-up: Waves 7-11 (2014-2024, ~10-12 years)
"""
import json
import os
import numpy as np
import pandas as pd

ELSA_RAW = os.environ.get("ELSA_RAW_DIR", str(Path(__file__).resolve().parents[2] / "raw_data" / "elsa"))
OUT_ROOT = os.path.join(os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[2])), "elsa_validation")
DATA_DIR = os.path.join(OUT_ROOT, "data")
TBL_DIR = os.path.join(OUT_ROOT, "tables")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(TBL_DIR, exist_ok=True)


def clean_neg(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return x.where(x >= 0, np.nan)


def ym_date(y: pd.Series, m: pd.Series, def_m: float = 7.0) -> pd.Series:
    yy = clean_neg(y)
    mm = clean_neg(m)
    mm = mm.where((mm >= 1) & (mm <= 12), def_m)
    return yy + (mm - 0.5) / 12.0


def load_raw_merged() -> pd.DataFrame:
    h_path = os.path.join(ELSA_RAW, "gh_elsa_h.dta")
    with pd.io.stata.StataReader(h_path) as sr:
        avail = set(sr.variable_labels().keys())

    cols = [
        "idauniq", "ragender", "raeducl",
        "r2mheight", "r4mheight", "r6mheight", "r8mheight",
        "r2iwnrsy", "r2iwnrsm", "r4iwnrsy", "r4iwnrsm", "r6iwnrsy", "r6iwnrsm",
        "r4mbmi", "r6mbmi", "r4agey", "r6agey", "r4mstat", "r6mstat",
        "r4smoken", "r6smoken", "r4drink", "r6drink",
        "r4arthre", "r6arthre", "r4osteoe", "r6osteoe",
        "r4hibpe", "r4diabe", "r4cancre", "r4lunge", "r4hearte", "r4stroke",
        "r6hibpe", "r6diabe", "r6cancre", "r6lunge", "r6hearte", "r6stroke",
        "r4painfr", "r6painfr", "r4sight", "r6sight", "r4sleepr", "r6sleepr",
        "r4fall1y", "r6fall", "r4fallinj", "r6fallinj",
        "r4wtresp", "r6wtresp",
    ]
    for w in [2, 4, 6]:
        for h in ["l", "r"]:
            for t in [1, 2, 3]:
                cols.append(f"r{w}{h}grip{t}")
    for w in range(1, 11):
        cols.extend([
            f"r{w}iwstat", f"r{w}iwy", f"r{w}iwm", f"r{w}hipe",
            f"r{w}adla", f"r{w}toilta", f"r{w}fallinj", f"r{w}fall",
        ])
        if w >= 2:
            cols.append(f"r{w}hip")

    cols = sorted(list(set(c for c in cols if c in avail)))
    print(f"[ELSA Step 1] Loading {len(cols)} columns from gh_elsa_h.dta ...")
    df = pd.read_stata(h_path, columns=cols, convert_categoricals=False)

    # Nurse W2, W4, W6 chair stand & height check
    for w, fn in [
        (4, "wave_4_nurse_data.dta"),
        (6, "wave_6_elsa_nurse_data_v2.dta"),
    ]:
        fp = os.path.join(ELSA_RAW, fn)
        nw = pd.read_stata(fp, columns=["idauniq", "mmrrfti", "mmrrre", "mmcrre"], convert_categoricals=False)
        nw = nw.drop_duplicates("idauniq").rename(columns={
            "mmrrfti": f"chair_time_w{w}",
            "mmrrre": f"chair_re_w{w}",
            "mmcrre": f"chair_single_w{w}",
        })
        df = df.merge(nw, on="idauniq", how="left")

    # Wave 11 core (2023-2024)
    w11_cols = [
        "idauniq", "iintdaty", "iintdatm", "hefrac", "hefla", "heflc",
        "headldr", "headlwa", "headlba", "headlea", "headlbe", "headlwc",
    ]
    w11 = pd.read_stata(os.path.join(ELSA_RAW, "wave_11_elsa_data_eul.dta"), columns=w11_cols, convert_categoricals=False)
    w11 = w11.drop_duplicates("idauniq").rename(columns={c: f"w11_{c}" for c in w11_cols if c != "idauniq"})
    df = df.merge(w11, on="idauniq", how="left")

    # Urban/Rural indicators (2001 Census for W4, 2011 Census for W6)
    ur01 = pd.read_stata(os.path.join(ELSA_RAW, "elsa_geog_urindewr_2001_eul.dta"), columns=["idauniq", "w4_urindewr_2001", "w6_urindewr_2001"], convert_categoricals=False).drop_duplicates("idauniq")
    ur11 = pd.read_stata(os.path.join(ELSA_RAW, "elsa_geog_urindewr_2011_eul.dta"), columns=["idauniq", "w6_urindewr_2011"], convert_categoricals=False).drop_duplicates("idauniq")
    df = df.merge(ur01, on="idauniq", how="left").merge(ur11, on="idauniq", how="left")

    # End-of-life death year files (for sensitivity competing death check beyond W6 + exact death year in W5-W6)
    eol_records = []
    for fn, ycol in [
        ("elsa_endoflife_w6archive.dta", "EiDateY"),
        ("elsa_endoflife_hcap2_w10.dta", "eidatey"),
        ("wave_11_elsa_eol_eul.dta", "eidatey"),
    ]:
        e = pd.read_stata(os.path.join(ELSA_RAW, fn), columns=["idauniq", ycol], convert_categoricals=False)
        e = e.rename(columns={ycol: "eol_dyear"})
        e["eol_dyear"] = clean_neg(e["eol_dyear"])
        e = e[e["eol_dyear"].between(2002, 2025)]
        eol_records.append(e)
    eol_all = pd.concat(eol_records, ignore_index=True).groupby("idauniq", as_index=False)["eol_dyear"].min()
    df = df.merge(eol_all, on="idauniq", how="left")

    # Also grab exact radyear from h_elsa_eol_a2 or W4-W6 iwstat
    print(f"[ELSA Step 1] Merged master shape: {df.shape}")
    return df


def build_landmark(df_raw: pd.DataFrame, landmark: int, height_waves: list[int], fu_waves: list[int], tag: str):
    d = df_raw.copy()
    flow = {}

    # Starting pool: interviewed at landmark wave
    in_lm = clean_neg(d[f"r{landmark}iwstat"]) == 1
    flow["01_landmark_interviewed"] = int(in_lm.sum())
    d = d[in_lm].copy().reset_index(drop=True)

    # Age >= 60 (ELSA hip fracture question eligibility!)
    d["age"] = clean_neg(d[f"r{landmark}agey"])
    keep_age = d["age"] >= 60.0
    flow["02_excluded_age_lt60_or_missing"] = int((~keep_age).sum())
    d = d[keep_age].copy().reset_index(drop=True)
    flow["03_age_ge60"] = len(d)

    # Exclude prior hip fracture up to landmark
    prior_hip = np.zeros(len(d), dtype=bool)
    for w in range(1, landmark + 1):
        if f"r{w}hipe" in d.columns:
            prior_hip |= (clean_neg(d[f"r{w}hipe"]) == 1)
        if f"r{w}hip" in d.columns:
            prior_hip |= (clean_neg(d[f"r{w}hip"]) == 1)
    flow["04_excluded_prior_hip_fx"] = int(prior_hip.sum())
    d = d[~prior_hip].copy().reset_index(drop=True)
    flow["05_hip_fx_free"] = len(d)

    # Measured standing heights & exact nurse-visit dates
    for w in height_waves:
        hm = clean_neg(d[f"r{w}mheight"]) * 100.0
        d[f"ht_w{w}"] = hm.where((hm >= 120.0) & (hm <= 210.0), np.nan)
        tn = ym_date(d[f"r{w}iwnrsy"], d[f"r{w}iwnrsm"])
        ti = ym_date(d[f"r{w}iwy"], d[f"r{w}iwm"])
        d[f"tn_w{w}"] = tn.fillna(ti)

    n = len(d)
    h_arr = np.column_stack([d[f"ht_w{w}"].to_numpy(dtype=float) for w in height_waves])
    t_arr = np.column_stack([d[f"tn_w{w}"].to_numpy(dtype=float) for w in height_waves])

    hl_slope = np.full(n, np.nan)
    hl_abs = np.full(n, np.nan)
    hl_rel = np.full(n, np.nan)
    base_ht = np.full(n, np.nan)
    n_ht = np.zeros(n, dtype=int)
    ht_span = np.full(n, np.nan)

    for i in range(n):
        ok = np.isfinite(h_arr[i]) & np.isfinite(t_arr[i])
        n_ht[i] = int(ok.sum())
        if n_ht[i] >= 2:
            ts = t_arr[i, ok]
            hs = h_arr[i, ok]
            span = ts[-1] - ts[0]
            if span > 0.5:
                ht_span[i] = span
                base_ht[i] = hs[0]
                hl_abs[i] = hs[0] - hs[-1]
                hl_rel[i] = 100.0 * (hs[0] - hs[-1]) / hs[0]
                tm = ts.mean()
                hm = hs.mean()
                hl_slope[i] = -np.sum((ts - tm) * (hs - hm)) / np.sum((ts - tm) ** 2)

    d["n_ht"] = n_ht
    d["ht_span_yr"] = ht_span
    d["base_ht"] = base_ht
    d["hl_slope"] = hl_slope
    d["hl_abs_cm"] = hl_abs
    d["hl_rel_pct"] = hl_rel

    keep_ht = (d["n_ht"] >= 2) & d["hl_slope"].notna()
    flow["06_excluded_lt2_heights"] = int((~keep_ht).sum())
    d = d[keep_ht].copy().reset_index(drop=True)
    flow["07_with_ge2_heights"] = len(d)

    # Muscle strength / physical performance at landmark
    d["female"] = np.where(clean_neg(d["ragender"]).isna(), np.nan, (clean_neg(d["ragender"]) == 2).astype(float))
    gcols = [f"r{landmark}{h}grip{t}" for h in ["l", "r"] for t in [1, 2, 3] if f"r{landmark}{h}grip{t}" in d.columns]
    gmat = pd.DataFrame({c: clean_neg(d[c]) for c in gcols})
    gmat = gmat.where((gmat > 0.0) & (gmat < 100.0), np.nan)
    d["grip_max"] = gmat.max(axis=1)

    ch_t = clean_neg(d[f"chair_time_w{landmark}"])
    d["chair_sec"] = ch_t.where((ch_t >= 2.0) & (ch_t <= 60.0), np.nan)
    ch_single = pd.to_numeric(d[f"chair_single_w{landmark}"], errors="coerce")
    ch_re = pd.to_numeric(d[f"chair_re_w{landmark}"], errors="coerce")
    # Unable to complete 5 rises without arms (for S2a rescued sensitivity)
    d["chair_unable"] = (ch_single.isin([2, 3]) | ((ch_re >= 0) & (ch_re < 5))).astype(int)

    # EWGSOP2 primary: grip <27 M / <16 F OR 5-chair >15 s
    low_g_ew = ((d["female"] == 0) & (d["grip_max"] < 27.0)) | ((d["female"] == 1) & (d["grip_max"] < 16.0))
    low_c_ew = d["chair_sec"] > 15.0
    has_g = d["grip_max"].notna()
    has_c = d["chair_sec"].notna()

    ps_ew = np.full(len(d), np.nan)
    pos_ew = (has_g & low_g_ew) | (has_c & low_c_ew)
    ps_ew[pos_ew] = 1.0
    ps_ew[(~pos_ew) & (has_g | has_c)] = 0.0
    d["ps_ewgsop2"] = ps_ew

    # EWGSOP2 with unable-to-stand rescued as positive
    ps_ew_un = ps_ew.copy()
    ps_ew_un[d["chair_unable"] == 1] = 1.0
    d["ps_ewgsop2_unable"] = ps_ew_un

    # AWGS 2019 harmonized cutoff: grip <28 M / <18 F OR 5-chair >=12 s
    low_g_aw = ((d["female"] == 0) & (d["grip_max"] < 28.0)) | ((d["female"] == 1) & (d["grip_max"] < 18.0))
    low_c_aw = d["chair_sec"] >= 12.0
    ps_aw = np.full(len(d), np.nan)
    pos_aw = (has_g & low_g_aw) | (has_c & low_c_aw)
    ps_aw[pos_aw] = 1.0
    ps_aw[(~pos_aw) & (has_g | has_c)] = 0.0
    d["ps_awgs"] = ps_aw

    # Grip-only EWGSOP2
    d["ps_grip_only"] = np.where(has_g, low_g_ew.astype(float), np.nan)

    # Baseline 6-item ADL (bathing, dressing, eating, bed, walking + toileting = exact CHARLS 6-item ADL!)
    adl5_bl = clean_neg(d[f"r{landmark}adla"])
    toil_bl = clean_neg(d[f"r{landmark}toilta"])
    d["adl6_bl"] = adl5_bl + toil_bl

    # Landmark date = exact completion of ALL baseline exposures: max(main interview date, nurse visit date)
    t_main = ym_date(d[f"r{landmark}iwy"], d[f"r{landmark}iwm"])
    t_nurs = ym_date(d[f"r{landmark}iwnrsy"], d[f"r{landmark}iwnrsm"])
    t0 = np.fmax(t_main.to_numpy(dtype=float), t_nurs.to_numpy(dtype=float))
    # Track how many had nurse visit strictly after main interview (audit log)
    nurse_after_n = int(np.sum(np.isfinite(t_main) & np.isfinite(t_nurs) & (t_nurs > t_main)))
    flow["audit_nurse_after_main_interview_n"] = nurse_after_n
    d["t0_yr"] = pd.Series(t0, index=d.index)
    d["t_main_yr"] = t_main
    d["t_nurs_yr"] = t_nurs

    # Follow-up outcomes across Waves fu_waves (including Wave 11 2023-2024!)
    w_nom = {5: 2010.5, 6: 2012.5, 7: 2014.5, 8: 2016.5, 9: 2018.5, 10: 2022.0, 11: 2024.0}
    m_len = len(d)
    ev_hip = np.zeros(m_len, dtype=int)
    t_hip = np.full(m_len, np.nan)
    first_fx_wave = np.zeros(m_len, dtype=int)

    ev_adl6 = np.zeros(m_len, dtype=int)
    t_adl6 = np.full(m_len, np.nan)
    ev_fallinj = np.zeros(m_len, dtype=int)
    t_fallinj = np.full(m_len, np.nan)

    # ONS-linked population-complete mortality (Waves 5-6 only in public EUL)
    ev_dead_ons = np.zeros(m_len, dtype=int)
    t_dead_ons = np.full(m_len, np.nan)
    last_t_w6 = np.full(m_len, np.nan)

    # All known deaths (ONS W5-W6 + EOL interviews W10/W11)
    ev_dead_any = np.zeros(m_len, dtype=int)
    t_dead_any = np.full(m_len, np.nan)

    last_alive_t = np.full(m_len, np.nan)
    has_fu = np.zeros(m_len, dtype=bool)
    has_fu_w6 = np.zeros(m_len, dtype=bool)

    # Discrete-time wave-level panel for CLogLog sensitivity
    panel_rows = []

    iw_v = {w: clean_neg(d[f"r{w}iwstat"]).to_numpy(dtype=float) for w in fu_waves if w <= 10}
    tw_v = {w: ym_date(d[f"r{w}iwy"], d[f"r{w}iwm"]).to_numpy(dtype=float) for w in fu_waves if w <= 10}
    hip_v = {w: clean_neg(d[f"r{w}hip"]).to_numpy(dtype=float) for w in fu_waves if w <= 10}
    adl5_v = {w: clean_neg(d[f"r{w}adla"]).to_numpy(dtype=float) for w in fu_waves if w <= 10}
    toil_v = {w: clean_neg(d[f"r{w}toilta"]).to_numpy(dtype=float) for w in fu_waves if w <= 10}
    finj_v = {w: clean_neg(d[f"r{w}fallinj"]).to_numpy(dtype=float) for w in fu_waves if w <= 10}

    y11_v = clean_neg(d["w11_iintdaty"]).to_numpy(dtype=float)
    t11_v = ym_date(d["w11_iintdaty"], d["w11_iintdatm"]).to_numpy(dtype=float)
    hf11_v = clean_neg(d["w11_hefrac"]).to_numpy(dtype=float)
    fc11_v = clean_neg(d["w11_heflc"]).to_numpy(dtype=float)
    adl11_mat = np.column_stack([
        clean_neg(d[f"w11_{c}"]).to_numpy(dtype=float)
        for c in ["headldr", "headlwa", "headlba", "headlea", "headlbe", "headlwc"]
    ])
    adl11_sum = np.where(np.isnan(adl11_mat).any(axis=1), np.nan, adl11_mat.sum(axis=1))

    t0_v = d["t0_yr"].to_numpy(dtype=float)
    eol_dy = d["eol_dyear"].to_numpy(dtype=float)
    ids_v = d["idauniq"].to_numpy()

    for i in range(m_len):
        ti0 = t0_v[i]
        if not np.isfinite(ti0):
            continue
        prev_t = ti0
        f_fx = f_adl = f_fl = f_dons = f_dany = False
        for w in fu_waves:
            if w <= 10:
                st = iw_v[w][i]
                if st == 1 and np.isfinite(tw_v[w][i]) and tw_v[w][i] > ti0:
                    tw = tw_v[w][i]
                    has_fu[i] = True
                    if w <= 6:
                        has_fu_w6[i] = True
                        last_t_w6[i] = tw - ti0
                    if not f_fx:
                        is_fx = int(hip_v[w][i] == 1)
                        panel_rows.append((ids_v[i], w, max(0.1, tw - prev_t), is_fx))
                        if is_fx == 1:
                            ev_hip[i] = 1
                            t_hip[i] = 0.5 * (prev_t + tw) - ti0
                            first_fx_wave[i] = w
                            f_fx = True
                    a6 = adl5_v[w][i] + toil_v[w][i]
                    if np.isfinite(a6) and a6 >= 1 and not f_adl:
                        ev_adl6[i] = 1
                        t_adl6[i] = 0.5 * (prev_t + tw) - ti0
                        f_adl = True
                    if finj_v[w][i] == 1 and not f_fl:
                        ev_fallinj[i] = 1
                        t_fallinj[i] = 0.5 * (prev_t + tw) - ti0
                        f_fl = True
                    prev_t = tw
                    last_alive_t[i] = tw - ti0
                elif st == 5 and not f_dons:
                    # Official ONS-linked death between prev_t and wave w (W5 or W6)
                    has_fu[i] = True
                    has_fu_w6[i] = True
                    ev_dead_ons[i] = 1
                    ev_dead_any[i] = 1
                    f_dons = True
                    f_dany = True
                    if np.isfinite(eol_dy[i]) and eol_dy[i] >= np.floor(prev_t) and eol_dy[i] <= 2013:
                        dt = max(0.25, (eol_dy[i] + 0.5) - ti0)
                    else:
                        dt = max(0.25, 0.5 * (prev_t + w_nom[w]) - ti0)
                    t_dead_ons[i] = dt
                    t_dead_any[i] = dt
                    last_t_w6[i] = dt
            elif w == 11:
                if np.isfinite(y11_v[i]) and y11_v[i] >= 2023 and np.isfinite(t11_v[i]) and t11_v[i] > prev_t:
                    tw = t11_v[i]
                    has_fu[i] = True
                    if not f_fx:
                        is_fx = int(hf11_v[i] == 1)
                        panel_rows.append((ids_v[i], 11, max(0.1, tw - prev_t), is_fx))
                        if is_fx == 1:
                            ev_hip[i] = 1
                            t_hip[i] = 0.5 * (prev_t + tw) - ti0
                            first_fx_wave[i] = 11
                            f_fx = True
                    if np.isfinite(adl11_sum[i]) and adl11_sum[i] >= 1 and not f_adl:
                        ev_adl6[i] = 1
                        t_adl6[i] = 0.5 * (prev_t + tw) - ti0
                        f_adl = True
                    if fc11_v[i] == 1 and not f_fl:
                        ev_fallinj[i] = 1
                        t_fallinj[i] = 0.5 * (prev_t + tw) - ti0
                        f_fl = True
                    prev_t = tw
                    last_alive_t[i] = tw - ti0

        if np.isfinite(d["t0_yr"].iloc[i]) and np.isfinite(eol_dy[i]) and (not f_dany) and (eol_dy[i] + 0.5) > ti0:
            dt = max(0.25, (eol_dy[i] + 0.5) - ti0)
            if (not np.isfinite(last_alive_t[i])) or (dt >= last_alive_t[i]):
                has_fu[i] = True
                ev_dead_any[i] = 1
                t_dead_any[i] = dt

    d["has_fu"] = has_fu
    d["ev_hip"] = ev_hip
    d["first_fx_wave"] = first_fx_wave
    d["time_hip"] = np.where(ev_hip == 1, t_hip, np.where(ev_dead_any == 1, t_dead_any, last_alive_t))

    # Status for sensitive known-death competing risk (W5-W11)
    d["status_cr_any"] = np.where(ev_hip == 1, 1, np.where(ev_dead_any == 1, 2, 0))

    # Complete ONS W4->W6 window (for Landmark W4 only)
    d["ev_dead_ons_w6"] = ev_dead_ons
    d["time_dead_ons_w6"] = np.where(ev_dead_ons == 1, t_dead_ons, last_t_w6)
    d["ev_hip_w6"] = ((ev_hip == 1) & (first_fx_wave <= 6)).astype(int)
    d["status_cr_ons_w6"] = np.where(d["ev_hip_w6"] == 1, 1, np.where(ev_dead_ons == 1, 2, 0))
    d["time_hip_w6"] = np.where(d["ev_hip_w6"] == 1, t_hip, d["time_dead_ons_w6"])

    # Secondary outcomes
    d["ev_adl6"] = ev_adl6
    d["time_adl6"] = np.where(ev_adl6 == 1, t_adl6, np.where(ev_dead_any == 1, t_dead_any, last_alive_t))
    d["ev_fallinj"] = ev_fallinj
    d["time_fallinj"] = np.where(ev_fallinj == 1, t_fallinj, np.where(ev_dead_any == 1, t_dead_any, last_alive_t))

    # 15 CHARLS-matched covariates (all negative codes properly cleaned -> NaN!)
    d["bmi"] = clean_neg(d[f"r{landmark}mbmi"])
    d["bmi"] = d["bmi"].where((d["bmi"] >= 12.0) & (d["bmi"] <= 60.0), np.nan)
    ur_col = "w4_urindewr_2001" if landmark == 4 else "w6_urindewr_2011"
    ur = clean_neg(d[ur_col])
    if landmark == 6:
        ur = ur.fillna(clean_neg(d["w6_urindewr_2001"]))
    d["rural"] = np.where(ur.isna(), np.nan, (ur == 2).astype(float))

    edu = clean_neg(d["raeducl"])
    d["educ_hi"] = np.where(edu.isna(), np.nan, (edu >= 2).astype(float))
    mst = clean_neg(d[f"r{landmark}mstat"])
    d["married"] = np.where(mst.isna(), np.nan, mst.isin([1, 3]).astype(float))

    chr_cols = [f"r{landmark}{c}" for c in ["hibpe", "diabe", "cancre", "lunge", "hearte", "stroke"]]
    chr_df = pd.DataFrame({c: clean_neg(d[c]) for c in chr_cols})
    d["n_chron"] = np.where(chr_df.isna().all(axis=1), np.nan, chr_df.fillna(0).sum(axis=1))

    ar = clean_neg(d[f"r{landmark}arthre"])
    d["arthr"] = np.where(ar.isna(), np.nan, (ar == 1).astype(float))
    os_v = clean_neg(d[f"r{landmark}osteoe"])
    d["osteo"] = np.where(os_v.isna(), np.nan, (os_v == 1).astype(float))

    fcol = "r4fall1y" if landmark == 4 else "r6fall"
    fb = clean_neg(d[fcol])
    d["fall_bl"] = np.where(fb.isna(), np.nan, (fb == 1).astype(float))

    pn = clean_neg(d[f"r{landmark}painfr"])
    d["pain"] = np.where(pn.isna(), np.nan, (pn == 1).astype(float))
    sg = clean_neg(d[f"r{landmark}sight"])
    d["sight_poor"] = np.where(sg.isna(), np.nan, (sg >= 4).astype(float))
    sm = clean_neg(d[f"r{landmark}smoken"])
    d["smoke"] = np.where(sm.isna(), np.nan, (sm == 1).astype(float))
    dr = clean_neg(d[f"r{landmark}drink"])
    d["drink"] = np.where(dr.isna(), np.nan, (dr == 1).astype(float))
    sl = clean_neg(d[f"r{landmark}sleepr"])
    d["sleep_bad"] = np.where(sl.isna(), np.nan, (sl == 1).astype(float))
    d["wt_resp"] = clean_neg(d[f"r{landmark}wtresp"])

    # Exposure indicators (primary >=0.5 cm/yr)
    d["hl_05"] = (d["hl_slope"] >= 0.5).astype(int)

    # Extended cohort BEFORE excluding missing ps_ewgsop2 (for S2a rescued unable-to-stand)
    keep_ext = d["ps_ewgsop2_unable"].notna() & d["has_fu"] & d["time_hip"].notna() & (d["time_hip"] > 0)
    d_ext = d[keep_ext].copy().reset_index(drop=True)

    # Strict main cohort (valid ps_ewgsop2 & follow-up)
    keep_ps = d["ps_ewgsop2"].notna()
    flow["08_excluded_missing_sarcopenia"] = int((~keep_ps).sum())
    d_ps = d[keep_ps].copy()
    keep_fu = d_ps["has_fu"] & d_ps["time_hip"].notna() & (d_ps["time_hip"] > 0)
    flow["09_excluded_no_followup"] = int((~keep_fu).sum())
    d_main = d_ps[keep_fu].copy().reset_index(drop=True)
    flow["10_final_main_n"] = len(d_main)
    flow["10b_final_main_nurse_after_interview_n"] = int(np.sum(np.isfinite(d_main["t_main_yr"]) & np.isfinite(d_main["t_nurs_yr"]) & (d_main["t_nurs_yr"] > d_main["t_main_yr"])))
    flow["11_final_hip_fx"] = int(d_main["ev_hip"].sum())
    flow["12_final_hip_fx_from_w11"] = int((d_main["first_fx_wave"] == 11).sum())
    flow["13_ext_unable_n"] = len(d_ext)
    flow["14_ext_unable_fx"] = int(d_ext["ev_hip"].sum())
    flow["15_rescued_unable_added"] = len(d_ext) - len(d_main)

    # Save compact clean columns
    keep_cols = [
        "idauniq", "age", "female", "rural", "educ_hi", "married", "bmi", "base_ht",
        "n_chron", "arthr", "osteo", "fall_bl", "pain", "sight_poor", "smoke", "drink", "sleep_bad",
        "wt_resp", "n_ht", "ht_span_yr", "hl_slope", "hl_abs_cm", "hl_rel_pct", "hl_05",
        "grip_max", "chair_sec", "chair_unable", "ps_ewgsop2", "ps_ewgsop2_unable", "ps_awgs", "ps_grip_only",
        "adl6_bl", "t0_yr", "ev_hip", "first_fx_wave", "time_hip", "status_cr_any",
        "ev_dead_ons_w6", "time_dead_ons_w6", "ev_hip_w6", "status_cr_ons_w6", "time_hip_w6",
        "ev_adl6", "time_adl6", "ev_fallinj", "time_fallinj",
    ]
    d_main[keep_cols].to_csv(os.path.join(DATA_DIR, f"elsa_{tag}_main.csv"), index=False)
    d_ext[keep_cols].to_csv(os.path.join(DATA_DIR, f"elsa_{tag}_ext_unable.csv"), index=False)

    # Save discrete-time panel for main cohort
    main_ids = set(d_main["idauniq"])
    panel_df = pd.DataFrame([r for r in panel_rows if r[0] in main_ids], columns=["idauniq", "wave", "dt_yr", "ev_hip"])
    panel_df.to_csv(os.path.join(DATA_DIR, f"elsa_{tag}_panel.csv"), index=False)

    print(f"\n[ELSA {tag}] Flowchart: {json.dumps(flow, indent=2)}")
    print(f"  Med FU: {d_main['time_hip'].median():.2f} yr (IQR {d_main['time_hip'].quantile(0.25):.2f}-{d_main['time_hip'].quantile(0.75):.2f}, max {d_main['time_hip'].max():.2f})")
    print(f"  Groups (EWGSOP2): Neither={((d_main['hl_05']==0)&(d_main['ps_ewgsop2']==0)).sum()}, HL={((d_main['hl_05']==1)&(d_main['ps_ewgsop2']==0)).sum()}, PS={((d_main['hl_05']==0)&(d_main['ps_ewgsop2']==1)).sum()}, Both={((d_main['hl_05']==1)&(d_main['ps_ewgsop2']==1)).sum()}")
    return flow


def main():
    df_raw = load_raw_merged()
    f4 = build_landmark(df_raw, landmark=4, height_waves=[2, 4], fu_waves=[5, 6, 7, 8, 9, 10, 11], tag="w4_4yr")
    f6 = build_landmark(df_raw, landmark=6, height_waves=[2, 4, 6], fu_waves=[7, 8, 9, 10, 11], tag="w6_multi")
    with open(os.path.join(TBL_DIR, "elsa_flowchart_counts.json"), "w", encoding="utf-8") as f:
        json.dump({"w4_4yr": f4, "w6_multi": f6}, f, indent=2)
    print("\n[ELSA Step 1] Completed successfully.")


if __name__ == "__main__":
    main()
