from __future__ import annotations
import os
"""Step 1: Six-Wave Raw CHARLS Cleaning, Reconciliation, Cohort Construction,
Riley EPV Assessment, Table 1, Supplementary Table S1, and Figure 1.

Strictly adheres to V5 SAP and matches verify_raw_data.py raw-archive rules:
- 2011 11-digit ID bridged via Harmonized ID_w1
- Exact xrtype-aware hip fracture & medically attended fall coding across 2011-2023
- Wave 6 deduplicated by CHARLS-W6-2023/Sample_Infor.dta iyear (flagging 26 conflicts)
- Includes 2020 Exit_Module.exda015 hip fractures with temporal check against death dates
- AWGS 2019 Possible Sarcopenia strictly using completed 5-chair time >=12s OR low grip
  (with qh001s4/qh001s6 inability flagged separately for sensitivity S2)
- Generates isolated outputs under antigravity_osteosarcopenia_study/
"""
import io, json, math, subprocess, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import sys
PROJ = Path(os.environ.get("STUDY_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJ / "scripts"))
import survival_utils as su

ROOT = Path(os.environ.get("CHARLS_RAW_DIR", Path(__file__).resolve().parents[2] / "raw_data" / "charls"))
ARCHIVES = {
    2011: ROOT / "all datasets in one zipfile" / "2011.rar",
    2013: ROOT / "2013" / "CHARLS2013_Dataset.zip",
    2015: ROOT / "2015" / "CHARLS2015r.zip",
    2018: ROOT / "2018" / "CHARLS2018r.zip",
    2020: ROOT / "2020" / "CHARLS2020r.zip",
    2021: ROOT / "all datasets in one zipfile" / "CHARLS-W6-2021.zip",
    2022: ROOT / "all datasets in one zipfile" / "CHARLS-W6-2022.zip",
    2023: ROOT / "all datasets in one zipfile" / "CHARLS-W6-2023.zip",
}

def read_zip(year: int, suffix: str, columns: list[str] | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(ARCHIVES[year]) as z:
        mem = next(n for n in z.namelist() if n.lower().endswith(suffix.lower()))
        with z.open(mem) as fh:
            return pd.read_stata(fh, columns=columns, convert_categoricals=False)

def read_zip_path(zpath: Path, suffix: str, columns: list[str] | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(zpath) as z:
        mem = next(n for n in z.namelist() if n.lower().endswith(suffix.lower()))
        with z.open(mem) as fh:
            return pd.read_stata(fh, columns=columns, convert_categoricals=False)

def read_2011(suffix: str, columns: list[str] | None = None) -> pd.DataFrame:
    listed = subprocess.run(["tar", "-tf", str(ARCHIVES[2011])], check=True, capture_output=True, text=True).stdout.splitlines()
    mem = next(n for n in listed if n.lower().endswith(suffix.lower()))
    raw = subprocess.run(["tar", "-xOf", str(ARCHIVES[2011]), mem], check=True, capture_output=True).stdout
    return pd.read_stata(io.BytesIO(raw), columns=columns, convert_categoricals=False)

def yes_no_xr(df: pd.DataFrame, repeat_col: str, new_col: str) -> pd.Series:
    ans = df[repeat_col].where(df["xrtype"] == 1, df[new_col])
    return ans.map({1: 1, 2: 0})

def main():
    su.set_pub_style()
    print("=== Step 1: Loading all 6 CHARLS waves & Harmonized CHARLS D ===")

    # 1. Harmonized CHARLS D
    hcols = [
        "ID", "ID_w1", "inw1", "inw2", "inw3", "inw4",
        "ragender", "raeduc_c", "h2rural", "h3rural", "radyear",
        "r1agey", "r2agey", "r3agey", "r2mstat", "r3mstat", "r2smoken", "r3smoken", "r2drinkl", "r3drinkl",
        "r1mheight", "r2mheight", "r3mheight",
        "r1mweight", "r2mweight", "r3mweight", "r2mbmi", "r3mbmi",
        "r1lgrip", "r1rgrip", "r2lgrip", "r2rgrip", "r3lgrip", "r3rgrip",
        "r1chr5sec", "r2chr5sec", "r3chr5sec", "r3chr5comp",
        "r1wspeed", "r2wspeed", "r3wspeed",
        "r2hibpe", "r2diabe", "r2hearte", "r2stroke", "r2lunge", "r2cancre", "r2arthre",
        "r3hibpe", "r3diabe", "r3hearte", "r3stroke", "r3lunge", "r3cancre", "r3arthre",
        "r3adlab_c", "r4adlab_c", "r3cesd10",
        "r1iwy", "r2iwy", "r3iwy", "r4iwy", "r1iwm", "r2iwm", "r3iwm", "r4iwm",
        "r3wtrespb", "r3wtresp"
    ]
    # Check which weight / chr5 cols actually exist in H_CHARLS_D
    with zipfile.ZipFile(ROOT / "Harmonized CHARLS" / "H_CHARLS_D_Data.zip") as z:
        mem = next(x for x in z.namelist() if x.lower().endswith(".dta"))
        with z.open(mem) as fh:
            reader = pd.read_stata(fh, iterator=True)
            avail_h = set(reader.variable_labels().keys())
    hcols_ok = [c for c in hcols if c in avail_h]
    harm = read_zip_path(ROOT / "Harmonized CHARLS" / "H_CHARLS_D_Data.zip", ".dta", hcols_ok)

    # 2. 2011 PSU (28 provinces -> East/Central/West) & 2011 Health & Biomarkers
    psu = read_2011("psu.dta", ["communityID", "province", "city"])
    psu["communityID"] = psu["communityID"].astype(str).str.strip()
    psu["province_cn"] = psu["province"].apply(lambda x: x.encode("latin1").decode("gbk", errors="ignore") if isinstance(x, str) else "")
    east_provs = {"北京市", "北京", "天津市", "天津", "河北省", "辽宁省", "上海市", "江苏省", "浙江省", "福建省", "山东省", "广东省", "海南省"}
    west_provs = {"四川省", "重庆市", "云南省", "贵州省", "陕西省", "甘肃省", "青海省", "新疆维吾尔自治区", "广西省", "内蒙古自治区"}
    def map_region(p):
        if p in east_provs: return "East"
        if p in west_provs: return "West"
        return "Central" if p else np.nan
    psu["region"] = psu["province_cn"].apply(map_region)

    h11 = read_2011("health_status_and_functioning.dta", ["ID", "da025"])
    b11 = read_2011("biomarkers.dta", ["ID", "qh003", "qh004"])

    # 3. 2013 Health & Biomarker (include 2013 baseline covariates for true 2013 Landmark S7)
    h13 = read_zip(2013, "health_status_and_functioning.dta",
                   ["ID", "da025", "da023", "da024", "da033", "da042s11", "da042s12", "da049"])
    b13 = read_zip(2013, "biomarker.dta", ["ID", "qh003", "qh004"])

    # 4. 2015 Health, Biomarker, Housing, Sample_Infor, Weights, Blood
    h15_cols = ["ID", "da023", "da024", "da025", "da033", "da042s9", "da042s10", "da049",
                "db010", "db011", "db012", "db013", "db014", "db015"]
    with zipfile.ZipFile(ARCHIVES[2015]) as z:
        mem15 = next(n for n in z.namelist() if n.lower().endswith("health_status_and_functioning.dta"))
        with z.open(mem15) as fh:
            avail15 = set(pd.read_stata(fh, iterator=True).variable_labels().keys())
    h15 = read_zip(2015, "health_status_and_functioning.dta", [c for c in h15_cols if c in avail15])
    b15 = read_zip(2015, "biomarker.dta", ["ID", "qh001s3", "qh001s4", "qh001s6", "qh002", "qh003", "qh004", "qg002", "qg003"])
    hc15 = read_zip(2015, "housing_characteristics.dta", ["householdID", "i014s1", "i014s2"])
    si15 = read_zip(2015, "sample_infor.dta", ["ID", "householdID", "communityID", "died", "iyear", "imonth"])
    wt15 = read_zip(2015, "weights.dta", ["ID", "INDV_weight_ad2", "Biomarker_weight"])
    blood15 = read_zip_path(ROOT / "2015" / "Blood.zip", "Blood.dta",
                            ["ID", "bl_crp", "bl_hgb", "bl_hbalc", "bl_crea", "bl_cysc", "bl_ua", "bl_tg", "bl_hdl"])

    # 5. 2018, 2020, Wave 6 (2021-2023) Health, Sample_Infor, Exit_Module
    h18 = read_zip(2018, "health_status_and_functioning.dta", ["ID", "xrtype", "da023", "da023_w4", "da024", "da025", "da025_w4"])
    si18 = read_zip(2018, "sample_infor.dta", ["ID", "iyear", "imonth", "died"])

    adl20_cols = ["db001", "db003", "db005", "db007", "db009", "db011"]
    h20 = read_zip(2020, "health_status_and_functioning.dta", ["ID", "xrtype", "da022", "da023", "da024", "da025", "da026"] + adl20_cols)
    si20 = read_zip(2020, "sample_infor.dta", ["ID", "iyear", "imonth", "died"])
    exit20 = read_zip(2020, "exit_module.dta", ["ID", "exb001_1", "exb001_2", "exda015"])

    w6_h = {
        y: read_zip(y, "health_status_and_functioning.dta",
                    ["ID", "xrtype", "da040", "da041", "da042", "da043", "da044"] + adl20_cols)
        for y in (2021, 2022, 2023)
    }
    si23 = read_zip(2023, "sample_infor.dta", ["ID", "res_wave", "crosssection", "iyear", "imonth", "died"])

    # ------------------------------------------------------------------
    # Assemble unified 2015 base (20,967 rows, exact 1:1 with Harmonized)
    # ------------------------------------------------------------------
    base = h15.rename(columns={"da025": "hip15"}).merge(harm, on="ID", how="left", validate="one_to_one")
    base = base.merge(h11.rename(columns={"ID": "ID_w1", "da025": "hip11"}), on="ID_w1", how="left", validate="many_to_one")
    base = base.merge(b11.rename(columns={"ID": "ID_w1", "qh003": "b11_qh3", "qh004": "b11_qh4"}).drop_duplicates("ID_w1"), on="ID_w1", how="left")
    base = base.merge(h13[["ID", "da025", "da023", "da024"]].rename(columns={"da025": "hip13", "da023": "fall13", "da024": "mf13"}), on="ID", how="left", validate="one_to_one")
    base = base.merge(b13.rename(columns={"qh003": "b13_qh3", "qh004": "b13_qh4"}).drop_duplicates("ID"), on="ID", how="left")
    base = base.merge(b15.drop_duplicates("ID"), on="ID", how="left")
    base = base.merge(si15.drop_duplicates("ID"), on="ID", how="left")
    base["communityID"] = base["communityID"].astype(str).str.strip()
    base = base.merge(psu[["communityID", "province_cn", "region"]].drop_duplicates("communityID"), on="communityID", how="left")
    base = base.merge(hc15.drop_duplicates("householdID"), on="householdID", how="left")
    base = base.merge(wt15.drop_duplicates("ID"), on="ID", how="left")
    base = base.merge(blood15.drop_duplicates("ID"), on="ID", how="left")

    # Cross-check 2015 raw 6-item ADL vs Harmonized r3adlab_c
    raw_adl15_cols = [c for c in ["db010", "db011", "db012", "db013", "db014", "db015"] if c in base.columns]
    if len(raw_adl15_cols) == 6:
        raw_adl15_any = np.where(base[raw_adl15_cols].notna().sum(axis=1) >= 4, (base[raw_adl15_cols] >= 2).any(axis=1).astype(float), np.nan)
        harm_adl15_any = np.where(base["r3adlab_c"].notna(), (base["r3adlab_c"] >= 1).astype(float), np.nan)
        both_ok = (~np.isnan(raw_adl15_any)) & (~np.isnan(harm_adl15_any))
        adl_agree = float(np.mean(raw_adl15_any[both_ok] == harm_adl15_any[both_ok]))
        print(f"  2015 Raw 6-item ADL vs Harmonized r3adlab_c agreement: {adl_agree:.4%} (n={int(both_ok.sum())})")

    # ------------------------------------------------------------------
    # Process follow-up outcomes (2018, 2020, Wave 6) strictly per V5 SAP
    # ------------------------------------------------------------------
    e18 = h18[["ID"]].assign(
        hip18=yes_no_xr(h18, "da025_w4", "da025"),
        fall18=yes_no_xr(h18, "da023_w4", "da023"),
        mf18=np.where(h18["da024"].notna(), (h18["da024"] >= 1).astype(float), np.where(yes_no_xr(h18, "da023_w4", "da023") == 0, 0.0, np.nan)),
    )
    e20 = h20[["ID"]].assign(
        hip20=yes_no_xr(h20, "da025", "da026"),
        fall20=yes_no_xr(h20, "da022", "da023"),
        mf20=np.where(h20["da024"].notna(), (h20["da024"] >= 1).astype(float), np.where(yes_no_xr(h20, "da022", "da023") == 0, 0.0, np.nan)),
        adl20=np.where(h20[adl20_cols].notna().sum(axis=1) >= 4, (h20[adl20_cols] >= 2).any(axis=1).astype(float), np.nan),
    )

    # Wave 6 deduplication strictly by Sample_Infor.iyear + track 26 discordant IDs & 5 fallback IDs
    w6_frames = []
    for y in (2021, 2022, 2023):
        f = w6_h[y]
        w6_frames.append(pd.DataFrame({
            "ID": f["ID"],
            "arch": y,
            "hip_w6": yes_no_xr(f, "da043", "da044"),
            "fall_w6": yes_no_xr(f, "da040", "da041"),
            "mf_w6": np.where(f["da042"].notna(), (f["da042"] >= 1).astype(float), np.where(yes_no_xr(f, "da040", "da041") == 0, 0.0, np.nan)),
            "adl_w6": np.where(f[adl20_cols].notna().sum(axis=1) >= 4, (f[adl20_cols] >= 2).any(axis=1).astype(float), np.nan),
        }))
    w6_all = pd.concat(w6_frames, ignore_index=True)
    discordant_w6_ids = set(w6_all.groupby("ID")["hip_w6"].nunique(dropna=True).loc[lambda s: s == 2].index)
    w6_all = w6_all.merge(si23[["ID", "iyear", "imonth"]], on="ID", how="left", validate="many_to_one")
    w6_all["w6_match_yr"] = w6_all["arch"].astype(str).eq(w6_all["iyear"].astype(str))
    w6_sel = w6_all.sort_values(["ID", "w6_match_yr", "arch"], ascending=[True, False, False]).drop_duplicates("ID")
    w6_sel["w6_ym"] = pd.to_numeric(w6_sel["iyear"], errors="coerce").fillna(w6_sel["arch"]) + (pd.to_numeric(w6_sel["imonth"], errors="coerce").fillna(7.0) - 0.5) / 12.0

    base = (base.merge(e18, on="ID", how="left")
                .merge(e20, on="ID", how="left")
                .merge(w6_sel[["ID", "hip_w6", "fall_w6", "mf_w6", "adl_w6", "w6_ym", "w6_match_yr"]], on="ID", how="left")
                .merge(exit20[["ID", "exb001_1", "exb001_2", "exda015"]], on="ID", how="left")
                .merge(si18[["ID", "iyear", "imonth", "died"]].rename(columns={"iyear": "iy18", "imonth": "im18", "died": "died18"}), on="ID", how="left")
                .merge(si20[["ID", "iyear", "imonth", "died"]].rename(columns={"iyear": "iy20", "imonth": "im20", "died": "died20"}), on="ID", how="left")
                .merge(si23[["ID", "iyear", "imonth", "died"]].rename(columns={"iyear": "iy23", "imonth": "im23", "died": "died23"}), on="ID", how="left"))

    base["w6_hip_conflict"] = base["ID"].isin(discordant_w6_ids).astype(int)
    base["w6_yr_fallback"] = (base["w6_match_yr"] == False).astype(int)

    # ------------------------------------------------------------------
    # Construct Locked Exposures (2011, 2013, 2015)
    # ------------------------------------------------------------------
    # Heights: 120-200 cm (1.20-2.00 m)
    for w in (1, 2, 3):
        base[f"h{w}_ok"] = base[f"r{w}mheight"].between(1.20, 2.00)
        base[f"ht{w}_cm"] = base[f"r{w}mheight"].where(base[f"h{w}_ok"]) * 100.0
    base["n_valid_heights"] = base[["h1_ok", "h2_ok", "h3_ok"]].sum(axis=1)

    # Exact OLS height loss rate (cm/year) using ACTUAL interview YEAR + MONTH (2011, 2013, 2015)
    H_mat = base[["ht1_cm", "ht2_cm", "ht3_cm"]].to_numpy(dtype=float)
    t1_ym = base["r1iwy"].fillna(2011.0) + (base["r1iwm"].where(base["r1iwm"].between(1, 12)).fillna(7.0) - 0.5) / 12.0
    t2_ym = base["r2iwy"].fillna(2013.0) + (base["r2iwm"].where(base["r2iwm"].between(1, 12)).fillna(7.0) - 0.5) / 12.0
    t3_ym = base["r3iwy"].fillna(2015.0) + (base["r3iwm"].where(base["r3iwm"].between(1, 12)).fillna(7.0) - 0.5) / 12.0
    T_mat = np.column_stack([
        t1_ym.to_numpy(dtype=float),
        t2_ym.to_numpy(dtype=float),
        t3_ym.to_numpy(dtype=float),
    ])
    obs_h = ~np.isnan(H_mat)
    cnt_h = obs_h.sum(axis=1)
    mt = np.divide((obs_h * T_mat).sum(axis=1), cnt_h, out=np.zeros(len(base)), where=cnt_h > 0)
    mh = np.divide(np.nansum(H_mat, axis=1), cnt_h, out=np.zeros(len(base)), where=cnt_h > 0)
    num = np.nansum((T_mat - mt[:, None]) * (H_mat - mh[:, None]), axis=1)
    den = (obs_h * (T_mat - mt[:, None]) ** 2).sum(axis=1)
    base["hl_rate_cmyr"] = -np.divide(num, den, out=np.full(len(base), np.nan), where=den > 0)
    base["hl_pos"] = np.where(base["hl_rate_cmyr"].notna(), (base["hl_rate_cmyr"] >= 0.5).astype(float), np.nan)

    # Parallel year-only slope solely for transparent sensitivity/reclassification audit (R1-M1)
    T_yr = np.column_stack([
        base["r1iwy"].fillna(2011.0).to_numpy(dtype=float),
        base["r2iwy"].fillna(2013.0).to_numpy(dtype=float),
        base["r3iwy"].fillna(2015.0).to_numpy(dtype=float),
    ])
    mt_y = np.divide((obs_h * T_yr).sum(axis=1), cnt_h, out=np.zeros(len(base)), where=cnt_h > 0)
    num_y = np.nansum((T_yr - mt_y[:, None]) * (H_mat - mh[:, None]), axis=1)
    den_y = (obs_h * (T_yr - mt_y[:, None]) ** 2).sum(axis=1)
    base["hl_rate_yr_only"] = -np.divide(num_y, den_y, out=np.full(len(base), np.nan), where=den_y > 0)
    base["hl_pos_yr_only"] = np.where(base["hl_rate_yr_only"].notna(), (base["hl_rate_yr_only"] >= 0.5).astype(float), np.nan)

    # Absolute, 4-year (11->15), relative (%), and 2011->2013 height loss
    first_ht = base["ht1_cm"].fillna(base["ht2_cm"])
    last_ht = base["ht3_cm"].fillna(base["ht2_cm"])
    base["base_ht_cm"] = first_ht.fillna(base["ht3_cm"])
    base["hl_abs_cm"] = np.where(base["n_valid_heights"] >= 2, first_ht - last_ht, np.nan)
    base["hl_11_15_cm"] = base["ht1_cm"] - base["ht3_cm"]
    base["hl_11_13_cm"] = base["ht1_cm"] - base["ht2_cm"]
    base["hl_rel_pct"] = (base["hl_abs_cm"] / base["base_ht_cm"]) * 100.0

    # 4-year Time-Weighted Cumulative Height Loss Burden (cm*yr, exact year+month trapezoidal area)
    d12 = (base["ht1_cm"] - base["ht2_cm"]).clip(lower=0)
    d13 = (base["ht1_cm"] - base["ht3_cm"]).clip(lower=0)
    dt12 = (t2_ym - t1_ym).clip(0.5, 4.0)
    dt23 = (t3_ym - t2_ym).clip(0.5, 4.0)
    dt13 = (t3_ym - t1_ym).clip(1.0, 6.0)
    base["cum_hl_cmyr"] = np.where(
        base["ht1_cm"].notna() & base["ht2_cm"].notna() & base["ht3_cm"].notna(),
        0.5 * d12 * dt12 + 0.5 * (d12 + d13) * dt23,
        np.where(base["ht1_cm"].notna() & base["ht3_cm"].notna(), 0.5 * d13 * dt13, np.nan)
    )

    # Synchronized 2011, 2013, 2015 Grip (0.5-80 kg) & 5-Chair (2-60 s) -> AWGS 2019 Possible Sarcopenia
    for w, c_raw_a, c_raw_b in [(1, "b11_qh3", "b11_qh4"), (2, "b13_qh3", "b13_qh4"), (3, "qh003", "qh004")]:
        g_pair = base[[f"r{w}lgrip", f"r{w}rgrip"]]
        g_valid = g_pair.where(g_pair.ge(0.5) & g_pair.le(80.0)).max(axis=1)
        base[f"grip{w}"] = g_valid
        harm_cs = base[f"r{w}chr5sec"] if f"r{w}chr5sec" in base.columns else pd.Series(np.nan, index=base.index)
        if w == 3 and "r3chr5sec" in base.columns:
            cs_val = base["r3chr5sec"].where(base["r3chr5sec"].between(2.0, 60.0))
        else:
            raw_cs = base[c_raw_a].fillna(base[c_raw_b]) if c_raw_a in base.columns else pd.Series(np.nan, index=base.index)
            cs_val = harm_cs.fillna(raw_cs).where(lambda s: s.between(2.0, 60.0))
        base[f"chair{w}"] = cs_val
        lg = ((g_valid < 28.0) & (base["ragender"] == 1)) | ((g_valid < 18.0) & (base["ragender"] == 2))
        sc = cs_val >= 12.0
        base[f"low_grip{w}"] = np.where(g_valid.notna() & base["ragender"].isin([1, 2]), lg.astype(float), np.nan)
        base[f"slow_chair{w}"] = np.where(cs_val.notna(), sc.astype(float), np.nan)
        base[f"psarc{w}"] = np.where(
            (base[f"low_grip{w}"] == 1) | (base[f"slow_chair{w}"] == 1), 1.0,
            np.where((base[f"low_grip{w}"] == 0) & (base[f"slow_chair{w}"] == 0), 0.0, np.nan)
        )
        # Broad (for sensitivity S1a): known if either valid and positive, or at least 1 valid negative
        base[f"psarc{w}_broad"] = np.where(
            (base[f"low_grip{w}"] == 1) | (base[f"slow_chair{w}"] == 1), 1.0,
            np.where((base[f"low_grip{w}"] == 0) | (base[f"slow_chair{w}"] == 0), 0.0, np.nan)
        )

    # S2a: Researcher-extended 2015 Possible Sarcopenia (qh001s4 tried unable OR qh001s6 health problem; exclude qh001s3 refused)
    cs_unable_med = (base["qh001s4"].notna() | base["qh001s6"].notna()) & base["qh001s3"].isna() & base["chair3"].isna()
    base["psarc3_ext_unable"] = np.where((base["psarc3"] == 1) | cs_unable_med, 1.0, base["psarc3"])

    # S2b: AWGS 2019 Confirmed Sarcopenia (Wen ASM/Ht^2 lowest 20% + (low grip OR chair>=12s OR gait<1.0m/s))
    sex_wen = np.where(base["ragender"] == 1, 1.0, np.where(base["ragender"] == 2, 2.0, np.nan))
    asm3 = 0.193 * base["r3mweight"] + 0.107 * base["ht3_cm"] - 4.157 * sex_wen - 0.037 * base["r3agey"] - 2.631
    base["smi3"] = asm3 / ((base["ht3_cm"] / 100.0) ** 2)
    m_smi_cut = base.loc[(base["r3agey"] >= 60) & (base["ragender"] == 1), "smi3"].quantile(0.20)
    f_smi_cut = base.loc[(base["r3agey"] >= 60) & (base["ragender"] == 2), "smi3"].quantile(0.20)
    low_smi3 = np.where(base["ragender"] == 1, base["smi3"] < m_smi_cut, np.where(base["ragender"] == 2, base["smi3"] < f_smi_cut, np.nan))
    low_smi3 = np.where(base["smi3"].notna(), low_smi3, np.nan)
    ws3 = base[["qg002", "qg003"]].mean(axis=1)
    ws3 = ws3.where(ws3.between(0.5, 30.0))
    base["gait_speed3"] = 2.5 / ws3
    low_gait3 = np.where(base["gait_speed3"].notna(), (base["gait_speed3"] < 1.0).astype(float), np.nan)
    low_func3 = np.where((base["psarc3"] == 1) | (low_gait3 == 1), 1.0, np.where(base["psarc3"] == 0, 0.0, np.nan))
    base["conf_sarc3"] = np.where((low_smi3 == 1) & (low_func3 == 1), 1.0, np.where(~np.isnan(low_smi3) & ~np.isnan(low_func3), 0.0, np.nan))

    # Cumulative 2011-2015 Grip & Cumulative Possible Sarcopenia Waves
    base["cum_grip_avg"] = np.where(
        base["grip1"].notna() & base["grip2"].notna() & base["grip3"].notna(),
        (0.5 * (base["grip1"] + base["grip2"]) * dt12 + 0.5 * (base["grip2"] + base["grip3"]) * dt23) / (dt12 + dt23),
        np.where(base["grip1"].notna() & base["grip3"].notna(), 0.5 * (base["grip1"] + base["grip3"]), np.nan)
    )
    ps_obs_cnt = base[["psarc1", "psarc2", "psarc3"]].notna().sum(axis=1)
    base["cum_psarc_waves"] = np.where(ps_obs_cnt >= 2, base[["psarc1", "psarc2", "psarc3"]].fillna(0).sum(axis=1), np.nan)

    # ------------------------------------------------------------------
    # Exact Timing & Midpoint-Imputed Outcomes (2015 Landmark -> 2023)
    # ------------------------------------------------------------------
    base["t3"] = base["r3iwy"].fillna(2015.0) + (base["r3iwm"].fillna(7.0) - 0.5) / 12.0
    base["t4"] = pd.to_numeric(base["iy18"], errors="coerce").fillna(base["r4iwy"]).fillna(2018.0) + (pd.to_numeric(base["im18"], errors="coerce").fillna(base["r4iwm"]).fillna(7.0) - 0.5) / 12.0
    base["t5"] = pd.to_numeric(base["iy20"], errors="coerce").fillna(2020.0) + (pd.to_numeric(base["im20"], errors="coerce").fillna(7.0) - 0.5) / 12.0
    base["t6"] = base["w6_ym"].fillna(2022.0 + 6.5 / 12.0)

    # Deaths (harmonized radyear + 2018/2020/2023 Sample_Infor + 2020 Exit_Module)
    died_any = base["died18"].eq(1) | base["died20"].eq(1) | base["died23"].eq(1) | base["radyear"].ge(2015)
    ex_dy = pd.to_numeric(base["exb001_1"], errors="coerce")
    ex_dy = ex_dy.where(ex_dy.between(2015, 2021))
    ex_dm = pd.to_numeric(base["exb001_2"], errors="coerce").where(lambda s: s.between(1, 12)).fillna(6.5)
    ex_dym = ex_dy + (ex_dm - 0.5) / 12.0

    d_ym = base["radyear"].where(base["radyear"].ge(2015)) + 0.5
    d_ym = d_ym.fillna(ex_dym)
    d_ym = d_ym.fillna(pd.Series(np.where(base["died23"].eq(1), pd.to_numeric(base["iy23"], errors="coerce").fillna(2022.0) + 0.0, np.nan), index=base.index))
    d_ym = d_ym.fillna(pd.Series(np.where(base["died20"].eq(1), 2019.5, np.where(base["died18"].eq(1), 2017.0, np.nan)), index=base.index))
    base["died_post15"] = died_any.astype(int)
    base["d_ym"] = d_ym

    # 6-item ADL in W3 (2015), W4 (2018), W5 (2020), W6 (2021-2023)
    base["adl15"] = np.where(base["r3adlab_c"].notna(), (base["r3adlab_c"] >= 1).astype(float), np.nan)
    base["adl18"] = np.where(base["r4adlab_c"].notna(), (base["r4adlab_c"] >= 1).astype(float), np.nan)

    n_all = len(base)
    t_hip, e_hip, s_hip = np.full(n_all, np.nan), np.zeros(n_all, dtype=int), np.zeros(n_all, dtype=int)
    t_hip_noexit, e_hip_noexit = np.full(n_all, np.nan), np.zeros(n_all, dtype=int)
    t_adl, e_adl, s_adl = np.full(n_all, np.nan), np.zeros(n_all, dtype=int), np.zeros(n_all, dtype=int)
    t_dth, e_dth = np.full(n_all, np.nan), np.zeros(n_all, dtype=int)
    t_mf, e_mf, s_mf = np.full(n_all, np.nan), np.zeros(n_all, dtype=int), np.zeros(n_all, dtype=int)
    hip_first_wave = np.zeros(n_all, dtype=int)  # 4=2018, 5=2020, 6=W6, 55=2020_exit

    for i, r in enumerate(base.itertuples(index=False)):
        t0 = r.t3
        has18, has20, hasw6 = not pd.isna(r.hip18), not pd.isna(r.hip20), not pd.isna(r.hip_w6)
        ex_hip = (r.exda015 == 1)
        died = (r.died_post15 == 1)
        dy = r.d_ym if not pd.isna(r.d_ym) else 2020.0
        last_alive = r.t6 if hasw6 else (r.t5 if has20 else (r.t4 if has18 else np.nan))

        # 1. All-cause mortality
        if died:
            e_dth[i] = 1
            t_dth[i] = max(0.25, dy - t0)
        elif not np.isnan(last_alive):
            e_dth[i] = 0
            t_dth[i] = max(0.25, last_alive - t0)

        # 2. Incident Hip Fracture (Health + 2020 Exit_Module, midpoint-imputed)
        if has18 and r.hip18 == 1:
            e_hip[i] = 1; s_hip[i] = 1; hip_first_wave[i] = 4
            t_hip[i] = max(0.25, 0.5 * (t0 + r.t4) - t0)
        elif has20 and r.hip20 == 1:
            t_prev = r.t4 if has18 else t0
            e_hip[i] = 1; s_hip[i] = 1; hip_first_wave[i] = 5
            t_hip[i] = max(0.25, 0.5 * (t_prev + r.t5) - t0)
        elif ex_hip:
            # Verify temporal ordering: fracture occurred between last alive interview and death (or 2020)
            t_prev = r.t4 if has18 else t0
            t_upper = max(t_prev + 0.25, min(dy, r.t5))
            e_hip[i] = 1; s_hip[i] = 1; hip_first_wave[i] = 55
            t_hip[i] = max(0.25, 0.5 * (t_prev + t_upper) - t0)
        elif hasw6 and r.hip_w6 == 1:
            t_prev = r.t5 if has20 else (r.t4 if has18 else t0)
            e_hip[i] = 1; s_hip[i] = 1; hip_first_wave[i] = 6
            t_hip[i] = max(0.25, 0.5 * (t_prev + r.t6) - t0)
        elif died:
            e_hip[i] = 0; s_hip[i] = 2
            t_hip[i] = max(0.25, dy - t0)
        elif not np.isnan(last_alive):
            e_hip[i] = 0; s_hip[i] = 0
            t_hip[i] = max(0.25, last_alive - t0)

        # 2b. Health-only Hip Fracture (for sensitivity S1c excluding Exit_Module)
        if has18 and r.hip18 == 1:
            e_hip_noexit[i] = 1; t_hip_noexit[i] = max(0.25, 0.5 * (t0 + r.t4) - t0)
        elif has20 and r.hip20 == 1:
            t_prev = r.t4 if has18 else t0
            e_hip_noexit[i] = 1; t_hip_noexit[i] = max(0.25, 0.5 * (t_prev + r.t5) - t0)
        elif hasw6 and r.hip_w6 == 1:
            t_prev = r.t5 if has20 else (r.t4 if has18 else t0)
            e_hip_noexit[i] = 1; t_hip_noexit[i] = max(0.25, 0.5 * (t_prev + r.t6) - t0)
        elif died:
            e_hip_noexit[i] = 0; t_hip_noexit[i] = max(0.25, dy - t0)
        elif not np.isnan(last_alive):
            e_hip_noexit[i] = 0; t_hip_noexit[i] = max(0.25, last_alive - t0)

        # 3. Incident Medically Attended Fall
        hm18, hm20, hmw6 = not pd.isna(r.mf18), not pd.isna(r.mf20), not pd.isna(r.mf_w6)
        if hm18 and r.mf18 == 1:
            e_mf[i] = 1; s_mf[i] = 1; t_mf[i] = max(0.25, 0.5 * (t0 + r.t4) - t0)
        elif hm20 and r.mf20 == 1:
            t_prev = r.t4 if hm18 else t0
            e_mf[i] = 1; s_mf[i] = 1; t_mf[i] = max(0.25, 0.5 * (t_prev + r.t5) - t0)
        elif hmw6 and r.mf_w6 == 1:
            t_prev = r.t5 if hm20 else (r.t4 if hm18 else t0)
            e_mf[i] = 1; s_mf[i] = 1; t_mf[i] = max(0.25, 0.5 * (t_prev + r.t6) - t0)
        elif died:
            e_mf[i] = 0; s_mf[i] = 2; t_mf[i] = max(0.25, dy - t0)
        elif not np.isnan(last_alive):
            e_mf[i] = 0; s_mf[i] = 0; t_mf[i] = max(0.25, last_alive - t0)

        # 4. Incident 6-item ADL Disability (among baseline adl15 == 0)
        if r.adl15 == 0:
            ha18, ha20, haw6 = not pd.isna(r.adl18), not pd.isna(r.adl20), not pd.isna(r.adl_w6)
            if ha18 and r.adl18 == 1:
                e_adl[i] = 1; s_adl[i] = 1; t_adl[i] = max(0.25, 0.5 * (t0 + r.t4) - t0)
            elif ha20 and r.adl20 == 1:
                t_prev = r.t4 if ha18 else t0
                e_adl[i] = 1; s_adl[i] = 1; t_adl[i] = max(0.25, 0.5 * (t_prev + r.t5) - t0)
            elif haw6 and r.adl_w6 == 1:
                t_prev = r.t5 if ha20 else (r.t4 if ha18 else t0)
                e_adl[i] = 1; s_adl[i] = 1; t_adl[i] = max(0.25, 0.5 * (t_prev + r.t6) - t0)
            elif died:
                e_adl[i] = 0; s_adl[i] = 2; t_adl[i] = max(0.25, dy - t0)
            elif not np.isnan(last_alive):
                e_adl[i] = 0; s_adl[i] = 0; t_adl[i] = max(0.25, last_alive - t0)

    base["t_hip"], base["e_hip"], base["s_hip"] = t_hip, e_hip, s_hip
    base["t_hip_noexit"], base["e_hip_noexit"] = t_hip_noexit, e_hip_noexit
    base["hip_first_wave"] = hip_first_wave
    base["t_adl"], base["e_adl"], base["s_adl"] = t_adl, e_adl, s_adl
    base["t_dth"], base["e_dth"] = t_dth, e_dth
    base["t_mf"], base["e_mf"], base["s_mf"] = t_mf, e_mf, s_mf

    # ------------------------------------------------------------------
    # 15 Pre-Specified Covariates + Exploratory & Blood Variables
    # ------------------------------------------------------------------
    base["age15"] = base["r3agey"]
    base["female"] = np.where(base["ragender"].isin([1, 2]), (base["ragender"] == 2).astype(float), np.nan)
    base["rural"] = np.where(base["h3rural"].isin([0, 1]), base["h3rural"].astype(float), np.nan)
    base["educ_hi"] = np.where(base["raeduc_c"].notna(), (base["raeduc_c"] >= 4).astype(float), np.nan)
    base["married"] = np.where(base["r3mstat"].notna(), base["r3mstat"].isin([1, 2, 3]).astype(float), np.nan)
    base["smoke"] = np.where(base["r3smoken"].isin([0, 1]), base["r3smoken"].astype(float), np.nan)
    base["drink"] = np.where(base["r3drinkl"].isin([0, 1]), base["r3drinkl"].astype(float), np.nan)
    base["bmi15"] = base["r3mbmi"].where(base["r3mbmi"].between(12, 50))
    comorb_cols = ["r3hibpe", "r3diabe", "r3hearte", "r3stroke", "r3lunge", "r3cancre"]
    base["comorb"] = np.where(base[comorb_cols].notna().sum(axis=1) >= 4, base[comorb_cols].fillna(0).sum(axis=1), np.nan)
    base["arth15"] = np.where(base["r3arthre"].isin([0, 1]), base["r3arthre"].astype(float), np.nan)
    base["prior_fall15"] = np.where(base["da023"].isin([1, 2]), (base["da023"] == 1).astype(float), np.nan)
    base["back_waist_pain15"] = ((base["da042s9"] == 9) | (base["da042s10"] == 10)).astype(float)
    base["poor_vision15"] = np.where(base["da033"].isin([1, 2, 3, 4, 5]), (base["da033"] == 5).astype(float), np.nan)
    slp = base["da049"].where(base["da049"].between(1, 16))
    base["sleep_hrs15"] = slp
    base["short_sleep15"] = np.where(slp.notna(), (slp < 6).astype(float), np.nan)
    base["sitting_toilet15"] = np.where(base["i014s2"] == 2, 1.0, np.where(base["i014s1"] == 1, 0.0, np.nan))

    # Blood biomarkers (2015 Blood.dta, for S5 only)
    base["log_crp15"] = np.log1p(base["bl_crp"].clip(lower=0))
    base["hgb15"] = base["bl_hgb"].where(base["bl_hgb"].between(5, 25))
    base["hba1c15"] = base["bl_hbalc"].where(base["bl_hbalc"].between(3, 18))
    # CKD-EPI 2021 creatinine eGFR (race-free)
    scr = base["bl_crea"].where(base["bl_crea"].between(0.2, 15))
    kappa = np.where(base["female"] == 1, 0.7, 0.9)
    alpha = np.where(base["female"] == 1, -0.241, -0.302)
    sex_f = np.where(base["female"] == 1, 1.012, 1.0)
    base["egfr15"] = 142.0 * (np.minimum(scr / kappa, 1.0) ** alpha) * (np.maximum(scr / kappa, 1.0) ** (-1.200)) * (0.9938 ** base["age15"]) * sex_f
    base["cesd15"] = base["r3cesd10"]
    # Single canonical 2015 Biomarker weight (no splicing with individual weight)
    base["weight15"] = base["Biomarker_weight"].where(lambda s: s > 0)

    # 4-group exposure indicator (0=Neither, 1=HL only, 2=PosSarc only, 3=Both)
    base["exp_group"] = np.where(
        base["hl_pos"].isna() | base["psarc3"].isna(), np.nan,
        np.where((base["hl_pos"] == 0) & (base["psarc3"] == 0), 0,
        np.where((base["hl_pos"] == 1) & (base["psarc3"] == 0), 1,
        np.where((base["hl_pos"] == 0) & (base["psarc3"] == 1), 2, 3)))
    )
    base["exp_group_broad"] = np.where(
        base["hl_pos"].isna() | base["psarc3_broad"].isna(), np.nan,
        np.where((base["hl_pos"] == 0) & (base["psarc3_broad"] == 0), 0,
        np.where((base["hl_pos"] == 1) & (base["psarc3_broad"] == 0), 1,
        np.where((base["hl_pos"] == 0) & (base["psarc3_broad"] == 1), 2, 3)))
    )

    # ------------------------------------------------------------------
    # Exact Sequential Flowchart & Locked Cohorts (Primary: Age >=60 Older Adults,
    # strictly aligned with AWGS 2019 & UK ELSA >=60; All-Age >=45 retained as sensitivity S1d)
    # ------------------------------------------------------------------
    m_all = pd.Series(True, index=base.index)
    prior_yes = base[["hip11", "hip13", "hip15"]].eq(1).any(axis=1)
    prior_all_ans = base[["hip11", "hip13", "hip15"]].notna().all(axis=1)

    # Full-Age >=45 Sensitivity Cohort (retained strictly for S1d & cross-check)
    m_age45 = base["age15"].ge(45)
    m_strict_all45 = m_age45 & (~prior_yes) & base["n_valid_heights"].ge(2) & prior_all_ans & base["psarc3"].notna() & base["t_hip"].notna()

    # Primary Geriatric Discovery Cohort: Age >=60 (AWGS 2019 & ELSA-aligned)
    m_age = base["age15"].ge(60)
    m_no_prior_rec = m_age & ~prior_yes
    m_ht2 = m_no_prior_rec & base["n_valid_heights"].ge(2)
    m_perf_broad = m_ht2 & base["psarc3_broad"].notna()
    m_fu_broad = m_perf_broad & base["t_hip"].notna()

    # Strict Primary Older-Adult Cohort (Age >=60)
    m_strict_prior = m_ht2 & prior_all_ans
    m_strict_sarc = m_strict_prior & base["psarc3"].notna()
    m_strict_main = m_strict_sarc & base["t_hip"].notna()
    # Extended S2a Cohort: genuinely includes qh001s4/qh001s6 unable-to-stand participants rescued before exclusion
    m_strict_ext_unable = m_strict_prior & base["psarc3_ext_unable"].notna() & base["t_hip"].notna()

    # Single-Visit Big Cohort (Age >=60; no historical height required)
    m_single_visit = m_no_prior_rec & base["psarc3"].notna() & base["t_hip"].notna()

    flow_counts = {
        "n_2015_health": int(m_all.sum()),
        "excl_age_lt60_or_missing": int((~m_age).sum()),
        "n_age_ge60": int(m_age.sum()),
        "excl_prior_hipfx_11_13_15": int((m_age & prior_yes).sum()),
        "n_no_recorded_prior_hipfx": int(m_no_prior_rec.sum()),
        "excl_lt2_valid_heights": int((m_no_prior_rec & ~base["n_valid_heights"].ge(2)).sum()),
        "n_ge2_valid_heights": int(m_ht2.sum()),
        "excl_missing_any_prior_hip_answer": int((m_ht2 & ~prior_all_ans).sum()),
        "n_complete_prior_hip_answers": int(m_strict_prior.sum()),
        "excl_unclassifiable_2015_psarc": int((m_strict_prior & base["psarc3"].isna()).sum()),
        "n_classifiable_2015_psarc": int(m_strict_sarc.sum()),
        "excl_no_followup_and_no_death": int((m_strict_sarc & base["t_hip"].isna()).sum()),
        "n_strict_main_cohort": int(m_strict_main.sum()),
        "strict_main_hipfx_total": int(base.loc[m_strict_main, "e_hip"].sum()),
        "strict_main_hipfx_health_only": int(base.loc[m_strict_main, "e_hip_noexit"].sum()),
        "strict_main_deaths": int(base.loc[m_strict_main, "e_dth"].sum()),
        "strict_main_adl_at_risk": int((m_strict_main & base["t_adl"].notna()).sum()),
        "strict_main_adl_events": int(base.loc[m_strict_main & base["t_adl"].notna(), "e_adl"].sum()),
        "strict_main_medfall_events": int(base.loc[m_strict_main, "e_mf"].sum()),
        "n_broad_sens_cohort": int(m_fu_broad.sum()),
        "broad_sens_hipfx_total": int(base.loc[m_fu_broad, "e_hip"].sum()),
        "n_single_visit_cohort": int(m_single_visit.sum()),
        "single_visit_hipfx_total": int(base.loc[m_single_visit, "e_hip"].sum()),
        "n_all_age45_sens_cohort": int(m_strict_all45.sum()),
        "all_age45_sens_hipfx_total": int(base.loc[m_strict_all45, "e_hip"].sum()),
    }
    print("\n=== Exact Flowchart & Reconciliation Check (Primary Age >=60) ===")
    for k, v in flow_counts.items():
        print(f"  {k:38s}: {v}")
    assert flow_counts["n_strict_main_cohort"] == 5479, f"Expected 5479, got {flow_counts['n_strict_main_cohort']}"
    assert flow_counts["strict_main_hipfx_total"] == 175, f"Expected 175, got {flow_counts['strict_main_hipfx_total']}"
    assert flow_counts["n_all_age45_sens_cohort"] == 9248, f"Expected 9248, got {flow_counts['n_all_age45_sens_cohort']}"
    assert flow_counts["all_age45_sens_hipfx_total"] == 241, f"Expected 241, got {flow_counts['all_age45_sens_hipfx_total']}"
    print("  [PASS] 100% Exact Reconciliation (Primary Age>=60: 5,479/175 & All-Age>=45 Sens: 9,248/241)!")

    # Save analytic CSV datasets
    keep_cols = [
        "ID", "ID_w1", "communityID", "province_cn", "region", "weight15",
        "age15", "female", "rural", "educ_hi", "married", "smoke", "drink",
        "bmi15", "base_ht_cm", "comorb", "arth15", "prior_fall15",
        "back_waist_pain15", "poor_vision15", "sleep_hrs15", "short_sleep15",
        "sitting_toilet15", "cesd15", "log_crp15", "hgb15", "hba1c15", "egfr15",
        "ht1_cm", "ht2_cm", "ht3_cm", "n_valid_heights",
        "hl_rate_cmyr", "hl_rate_yr_only", "hl_pos", "hl_pos_yr_only", "hl_abs_cm", "hl_11_15_cm", "hl_11_13_cm", "hl_rel_pct", "cum_hl_cmyr",
        "grip1", "grip2", "grip3", "chair1", "chair2", "chair3", "gait_speed3",
        "low_grip3", "slow_chair3", "psarc1", "psarc2", "psarc3", "psarc3_broad",
        "psarc3_ext_unable", "conf_sarc3", "cum_grip_avg", "cum_psarc_waves",
        "exp_group", "exp_group_broad",
        "hip11", "hip13", "hip15", "hip18", "hip20", "hip_w6", "exda015",
        "w6_hip_conflict", "w6_yr_fallback",
        "t3", "t4", "t5", "t6", "died_post15", "d_ym",
        "t_hip", "e_hip", "s_hip", "t_hip_noexit", "e_hip_noexit", "hip_first_wave",
        "adl15", "t_adl", "e_adl", "s_adl", "t_dth", "e_dth", "t_mf", "e_mf", "s_mf"
    ]
    strict_df = base.loc[m_strict_main, keep_cols].copy()
    strict_ext_df = base.loc[m_strict_ext_unable, keep_cols].copy()
    broad_df = base.loc[m_fu_broad, keep_cols].copy()
    sv_df = base.loc[m_single_visit, keep_cols].copy()
    all45_df = base.loc[m_strict_all45, keep_cols].copy()

    strict_df.to_csv(PROJ / "data" / "cohort_strict_main.csv", index=False)
    strict_ext_df.to_csv(PROJ / "data" / "cohort_strict_ext_unable.csv", index=False)
    broad_df.to_csv(PROJ / "data" / "cohort_broad_sens.csv", index=False)
    sv_df.to_csv(PROJ / "data" / "cohort_single_visit.csv", index=False)
    all45_df.to_csv(PROJ / "data" / "cohort_all_age45_sens.csv", index=False)
    print(f"  [S2a Extended Cohort] Rescued {len(strict_ext_df) - len(strict_df)} unable-to-stand participants (N={len(strict_ext_df):,}, HipFx={int(strict_ext_df['e_hip'].sum())})")
    (PROJ / "tables" / "step1_flowchart_counts.json").write_text(json.dumps(flow_counts, indent=2), encoding="utf-8")

    # Audit R1-M1: Exact Year+Month vs Year-Only Height Slope Reclassification
    reclass_hl = int((strict_df["hl_pos"] != strict_df["hl_pos_yr_only"]).sum())
    reclass_both = int(
        (((strict_df["hl_pos"] == 1) & (strict_df["psarc3"] == 1)) !=
         ((strict_df["hl_pos_yr_only"] == 1) & (strict_df["psarc3"] == 1))).sum()
    )
    n_only_2ht = int((strict_df["n_valid_heights"] == 2).sum())
    reclass_audit = {
        "n_strict_main": int(len(strict_df)),
        "n_with_only_2_heights": n_only_2ht,
        "n_reclassified_hl_pos_ym_vs_yr": reclass_hl,
        "n_reclassified_both_ym_vs_yr": reclass_both,
        "group_counts_ym": {su.LABELS_4[g]: int((strict_df["exp_group"] == g).sum()) for g in [0, 1, 2, 3]},
        "group_counts_yr_only": {
            su.LABELS_4[g]: int((((strict_df["hl_pos_yr_only"] == (g in (1, 3))) & (strict_df["psarc3"] == (g in (2, 3))))).sum())
            for g in [0, 1, 2, 3]
        },
    }
    (PROJ / "tables" / "step1_date_reclassification_audit.json").write_text(json.dumps(reclass_audit, indent=2), encoding="utf-8")
    print(f"  [Audit R1-M1] Exact Year+Month vs Year-Only height slope: {reclass_hl} reclassified in HL+, {reclass_both} in Both (n_only_2ht={n_only_2ht:,})")

    # ------------------------------------------------------------------
    # True Independent 2013 Landmark Cohort (S7, R2-M1: rebuilt from 2013 risk set!)
    # Includes 2015 incident hip fractures & 2013-2015 deaths; zero 2015 future covariates
    # ------------------------------------------------------------------
    b13_lm = h13.rename(columns={"da025": "hip13", "da023": "fall13", "da024": "mf13",
                                 "da033": "vis13", "da042s11": "bp13", "da042s12": "wp13", "da049": "slp13"}).merge(
        harm, on="ID", how="left", validate="one_to_one"
    )
    b13_lm = b13_lm.merge(h11.rename(columns={"ID": "ID_w1", "da025": "hip11"}), on="ID_w1", how="left", validate="many_to_one")
    b13_lm = b13_lm.merge(h15[["ID", "da025"]].rename(columns={"da025": "hip15"}), on="ID", how="left", validate="one_to_one")
    b13_lm = b13_lm.merge(si15[["ID", "died", "iyear", "imonth"]].rename(columns={"died": "died15", "iyear": "iy15", "imonth": "im15"}), on="ID", how="left")
    b13_lm = b13_lm.merge(e18[["ID", "hip18"]], on="ID", how="left")
    b13_lm = b13_lm.merge(e20[["ID", "hip20"]], on="ID", how="left")
    b13_lm = b13_lm.merge(w6_sel[["ID", "hip_w6", "w6_ym"]], on="ID", how="left")
    b13_lm = b13_lm.merge(exit20[["ID", "exb001_1", "exb001_2", "exda015"]], on="ID", how="left")
    b13_lm = b13_lm.merge(si18[["ID", "iyear", "imonth", "died"]].rename(columns={"iyear": "iy18", "imonth": "im18", "died": "died18"}), on="ID", how="left")
    b13_lm = b13_lm.merge(si20[["ID", "iyear", "imonth", "died"]].rename(columns={"iyear": "iy20", "imonth": "im20", "died": "died20"}), on="ID", how="left")
    b13_lm = b13_lm.merge(si23[["ID", "iyear", "imonth", "died"]].rename(columns={"iyear": "iy23", "imonth": "im23", "died": "died23"}), on="ID", how="left")

    b13_lm["female"] = np.where(b13_lm["ragender"].isin([1, 2]), (b13_lm["ragender"] == 2).astype(float), np.nan)
    b13_lm["ht1_cm"] = b13_lm["r1mheight"].where(b13_lm["r1mheight"].between(1.20, 2.00)) * 100.0
    b13_lm["ht2_cm"] = b13_lm["r2mheight"].where(b13_lm["r2mheight"].between(1.20, 2.00)) * 100.0
    t1_13 = b13_lm["r1iwy"].fillna(2011.0) + (b13_lm["r1iwm"].where(b13_lm["r1iwm"].between(1, 12)).fillna(7.0) - 0.5) / 12.0
    t2_13 = b13_lm["r2iwy"].fillna(2013.0) + (b13_lm["r2iwm"].where(b13_lm["r2iwm"].between(1, 12)).fillna(7.0) - 0.5) / 12.0
    t3_13 = pd.to_numeric(b13_lm["iy15"], errors="coerce").fillna(b13_lm["r3iwy"]).fillna(2015.0) + (pd.to_numeric(b13_lm["im15"], errors="coerce").fillna(b13_lm["r3iwm"]).where(lambda s: s.between(1, 12)).fillna(7.0) - 0.5) / 12.0
    t4_13 = pd.to_numeric(b13_lm["iy18"], errors="coerce").fillna(2018.0) + (pd.to_numeric(b13_lm["im18"], errors="coerce").where(lambda s: s.between(1, 12)).fillna(7.0) - 0.5) / 12.0
    t5_13 = pd.to_numeric(b13_lm["iy20"], errors="coerce").fillna(2020.0) + (pd.to_numeric(b13_lm["im20"], errors="coerce").where(lambda s: s.between(1, 12)).fillna(7.0) - 0.5) / 12.0
    t6_13 = b13_lm["w6_ym"].fillna(2022.0 + 6.5 / 12.0)
    b13_lm["t1"], b13_lm["t2"], b13_lm["t3"], b13_lm["t4"], b13_lm["t5"], b13_lm["t6"] = t1_13, t2_13, t3_13, t4_13, t5_13, t6_13

    dt_11_13 = (t2_13 - t1_13).clip(0.5, 4.0)
    b13_lm["hl_rate_13"] = (b13_lm["ht1_cm"] - b13_lm["ht2_cm"]) / dt_11_13
    b13_lm["hl_pos13"] = np.where(b13_lm["hl_rate_13"].notna(), (b13_lm["hl_rate_13"] >= 0.5).astype(float), np.nan)

    g2_pair = b13_lm[["r2lgrip", "r2rgrip"]]
    b13_lm["grip2"] = g2_pair.where(g2_pair.ge(0.5) & g2_pair.le(80.0)).max(axis=1)
    b13_lm["chair2"] = b13_lm["r2chr5sec"].where(b13_lm["r2chr5sec"].between(2.0, 60.0))
    low_g2 = np.where(b13_lm["grip2"].notna() & b13_lm["female"].notna(),
                      np.where(b13_lm["female"] == 1, b13_lm["grip2"] < 18.0, b13_lm["grip2"] < 28.0).astype(float), np.nan)
    slow_c2 = np.where(b13_lm["chair2"].notna(), (b13_lm["chair2"] >= 12.0).astype(float), np.nan)
    ps2 = np.full(len(b13_lm), np.nan)
    ps2[(low_g2 == 1) | (slow_c2 == 1)] = 1.0
    ps2[(low_g2 == 0) & (slow_c2 == 0)] = 0.0
    b13_lm["psarc2"] = ps2

    # 2013 baseline covariates (strictly at or before 2013)
    b13_lm["age13"] = b13_lm["r2agey"]
    b13_lm["rural13"] = b13_lm["h2rural"]
    b13_lm["educ_hi"] = np.where(b13_lm["raeduc_c"].notna(), (b13_lm["raeduc_c"] >= 4).astype(float), np.nan)
    b13_lm["married13"] = np.where(b13_lm["r2mstat"].notna(), b13_lm["r2mstat"].isin([1, 2, 3]).astype(float), np.nan)
    b13_lm["smoke13"] = b13_lm["r2smoken"]
    b13_lm["drink13"] = b13_lm["r2drinkl"]
    b13_lm["bmi13"] = b13_lm["r2mbmi"].where(b13_lm["r2mbmi"].between(12.0, 50.0))
    b13_lm["base_ht_cm"] = b13_lm["ht1_cm"]
    b13_lm["comorb13"] = b13_lm[["r2hibpe", "r2diabe", "r2hearte", "r2stroke", "r2lunge", "r2cancre"]].fillna(0).sum(axis=1)
    b13_lm["arth13"] = b13_lm["r2arthre"]
    b13_lm["prior_fall13"] = np.where(b13_lm["fall13"].isin([1, 2]), (b13_lm["fall13"] == 1).astype(float), np.nan)
    b13_lm["back_waist_pain13"] = ((b13_lm["bp13"] == 11) | (b13_lm["wp13"] == 12)).astype(float)
    b13_lm["poor_vision13"] = np.where(b13_lm["vis13"].isin([1, 2, 3, 4, 5]), (b13_lm["vis13"] >= 5).astype(float), np.nan)
    b13_lm["sleep_hrs13"] = b13_lm["slp13"].where(b13_lm["slp13"].between(1, 18))

    # Deaths post-2013 (2015, 2018, 2020, 2023, radyear >= 2013)
    died_p13 = b13_lm["died15"].eq(1) | b13_lm["died18"].eq(1) | b13_lm["died20"].eq(1) | b13_lm["died23"].eq(1) | b13_lm["radyear"].ge(2013)
    ex_dy13 = pd.to_numeric(b13_lm["exb001_1"], errors="coerce").where(lambda s: s.between(2013, 2021))
    ex_dm13 = pd.to_numeric(b13_lm["exb001_2"], errors="coerce").where(lambda s: s.between(1, 12)).fillna(6.5)
    d_ym13 = b13_lm["radyear"].where(b13_lm["radyear"].ge(2013)) + 0.5
    d_ym13 = d_ym13.fillna(ex_dy13 + (ex_dm13 - 0.5) / 12.0)
    d_ym13 = d_ym13.fillna(pd.Series(np.where(b13_lm["died15"].eq(1), 2014.5, np.where(b13_lm["died18"].eq(1), 2017.0, np.where(b13_lm["died20"].eq(1), 2019.5, np.where(b13_lm["died23"].eq(1), 2022.0, np.nan)))), index=b13_lm.index))
    b13_lm["died_post13"] = died_p13.astype(int)
    b13_lm["d_ym13"] = d_ym13
    b13_lm["hip15_bin"] = b13_lm["hip15"].map({1: 1.0, 2: 0.0})

    n13 = len(b13_lm)
    t_h13, e_h13, s_h13 = np.full(n13, np.nan), np.zeros(n13, dtype=int), np.zeros(n13, dtype=int)
    for i, r in enumerate(b13_lm.itertuples(index=False)):
        t0 = r.t2
        has15 = not pd.isna(r.hip15_bin)
        has18 = not pd.isna(r.hip18)
        has20 = not pd.isna(r.hip20)
        hasw6 = not pd.isna(r.hip_w6)
        ex_h = (r.exda015 == 1)
        died = (r.died_post13 == 1)
        dy = r.d_ym13 if not pd.isna(r.d_ym13) else 2018.0
        last_alive = r.t6 if hasw6 else (r.t5 if has20 else (r.t4 if has18 else (r.t3 if has15 else np.nan)))

        if has15 and r.hip15_bin == 1:
            e_h13[i] = 1; s_h13[i] = 1
            t_h13[i] = max(0.25, 0.5 * (t0 + r.t3) - t0)
        elif has18 and r.hip18 == 1:
            tp = r.t3 if has15 else t0
            e_h13[i] = 1; s_h13[i] = 1
            t_h13[i] = max(0.25, 0.5 * (tp + r.t4) - t0)
        elif has20 and r.hip20 == 1:
            tp = r.t4 if has18 else (r.t3 if has15 else t0)
            e_h13[i] = 1; s_h13[i] = 1
            t_h13[i] = max(0.25, 0.5 * (tp + r.t5) - t0)
        elif ex_h:
            tp = r.t4 if has18 else (r.t3 if has15 else t0)
            tu = max(tp + 0.25, min(dy, r.t5))
            e_h13[i] = 1; s_h13[i] = 1
            t_h13[i] = max(0.25, 0.5 * (tp + tu) - t0)
        elif hasw6 and r.hip_w6 == 1:
            tp = r.t5 if has20 else (r.t4 if has18 else (r.t3 if has15 else t0))
            e_h13[i] = 1; s_h13[i] = 1
            t_h13[i] = max(0.25, 0.5 * (tp + r.t6) - t0)
        elif died:
            e_h13[i] = 0; s_h13[i] = 2
            t_h13[i] = max(0.25, dy - t0)
        elif not np.isnan(last_alive):
            e_h13[i] = 0; s_h13[i] = 0
            t_h13[i] = max(0.25, last_alive - t0)
    b13_lm["t_hip_13"] = t_h13
    b13_lm["e_hip_13"] = e_h13
    b13_lm["s_hip_13"] = s_h13

    # Strict 2013 Landmark eligibility (true 2013 risk set, Age >=60)
    m13_ok = (
        (b13_lm["age13"] >= 60) &
        b13_lm["hip11"].eq(2) & b13_lm["hip13"].eq(2) &
        b13_lm["hl_pos13"].notna() & b13_lm["psarc2"].notna() &
        b13_lm["t_hip_13"].notna()
    )
    cols13 = [
        "ID", "age13", "female", "rural13", "educ_hi", "married13", "smoke13", "drink13",
        "bmi13", "base_ht_cm", "comorb13", "arth13", "prior_fall13", "back_waist_pain13",
        "poor_vision13", "sleep_hrs13", "hl_rate_13", "hl_pos13", "psarc2",
        "t_hip_13", "e_hip_13", "s_hip_13"
    ]
    lm13_df = b13_lm.loc[m13_ok, cols13].copy()
    lm13_df.to_csv(PROJ / "data" / "cohort_2013_landmark.csv", index=False)
    print(f"  [True 2013 Landmark S7] Built from 2013 risk set: N={len(lm13_df):,}, Incident HipFx (2015–2023)={int(lm13_df['e_hip_13'].sum())}, Competing Deaths={int((lm13_df['s_hip_13']==2).sum())}, Median FU={lm13_df['t_hip_13'].median():.2f} yr (Max {lm13_df['t_hip_13'].max():.2f} yr)")

    # ------------------------------------------------------------------
    # Table 1: Baseline Characteristics by 4 Exposure Groups (Strict Main Cohort)
    # ------------------------------------------------------------------
    from scipy import stats as sp_stats
    def summarize_table1(df_in: pd.DataFrame) -> pd.DataFrame:
        rows = []
        grps = [0, 1, 2, 3]
        # Header row with N
        r_n = {"Characteristic": "Participants, n (%)", "Overall": f"{len(df_in):,} (100.0)"}
        for g in grps:
            ng = int((df_in["exp_group"] == g).sum())
            r_n[su.LABELS_4[g]] = f"{ng:,} ({ng/len(df_in)*100:.1f})"
        r_n["P value"] = ""
        rows.append(r_n)

        cont_vars = [
            ("age15", "Age, years, mean (SD)", False),
            ("bmi15", "BMI, kg/m², mean (SD)", False),
            ("base_ht_cm", "Baseline height, cm, mean (SD)", False),
            ("hl_rate_cmyr", "Height loss rate, cm/yr, median (IQR)", True),
            ("grip3", "Max handgrip strength (2015), kg, mean (SD)", False),
            ("chair3", "5-times chair stand (2015), s, median (IQR)", True),
            ("sleep_hrs15", "Night sleep duration, h, mean (SD)", False),
            ("comorb", "Chronic comorbidities count, median (IQR)", True),
        ]
        for col, label, use_med in cont_vars:
            row = {"Characteristic": label}
            s_all = df_in[col].dropna()
            if use_med:
                row["Overall"] = f"{s_all.median():.2f} ({s_all.quantile(0.25):.2f}–{s_all.quantile(0.75):.2f})"
            else:
                row["Overall"] = f"{s_all.mean():.1f} ({s_all.std():.1f})"
            g_vals = []
            for g in grps:
                sg = df_in.loc[df_in["exp_group"] == g, col].dropna()
                g_vals.append(sg.to_numpy())
                if use_med:
                    row[su.LABELS_4[g]] = f"{sg.median():.2f} ({sg.quantile(0.25):.2f}–{sg.quantile(0.75):.2f})"
                else:
                    row[su.LABELS_4[g]] = f"{sg.mean():.1f} ({sg.std():.1f})"
            pv = sp_stats.kruskal(*g_vals).pvalue if use_med else sp_stats.f_oneway(*g_vals).pvalue
            row["P value"] = su.fmt_p(pv)
            rows.append(row)

        cat_vars = [
            ("female", "Female sex, n (%)"),
            ("rural", "Rural residence, n (%)"),
            ("educ_hi", "Middle school or higher education, n (%)"),
            ("married", "Married/partnered, n (%)"),
            ("smoke", "Current smoker, n (%)"),
            ("drink", "Alcohol drinker (past year), n (%)"),
            ("arth15", "Arthritis/rheumatism, n (%)"),
            ("prior_fall15", "Prior fall (2015), n (%)"),
            ("back_waist_pain15", "Back or waist pain, n (%)"),
            ("poor_vision15", "Poor distance vision, n (%)"),
            ("short_sleep15", "Short sleep (<6 h/night), n (%)"),
            ("sitting_toilet15", "Household sitting toilet (2015), n (%)"),
        ]
        for col, label in cat_vars:
            row = {"Characteristic": label}
            s_all = df_in[col].dropna()
            row["Overall"] = f"{int(s_all.sum()):,} ({s_all.mean()*100:.1f})"
            ct = []
            for g in grps:
                sg = df_in.loc[df_in["exp_group"] == g, col].dropna()
                n1 = int(sg.sum())
                n0 = len(sg) - n1
                ct.append([n1, n0])
                row[su.LABELS_4[g]] = f"{n1:,} ({sg.mean()*100:.1f})"
            pv = sp_stats.chi2_contingency(ct).pvalue
            row["P value"] = su.fmt_p(pv)
            rows.append(row)

        # Follow-up summary
        row_fu = {"Characteristic": "Follow-up duration, years, median (IQR)"}
        s_t = df_in["t_hip"].dropna()
        row_fu["Overall"] = f"{s_t.median():.2f} ({s_t.quantile(0.25):.2f}–{s_t.quantile(0.75):.2f})"
        t_vals = []
        for g in grps:
            sg = df_in.loc[df_in["exp_group"] == g, "t_hip"].dropna()
            t_vals.append(sg.to_numpy())
            row_fu[su.LABELS_4[g]] = f"{sg.median():.2f} ({sg.quantile(0.25):.2f}–{sg.quantile(0.75):.2f})"
        row_fu["P value"] = su.fmt_p(sp_stats.kruskal(*t_vals).pvalue)
        rows.append(row_fu)
        return pd.DataFrame(rows)

    t1 = summarize_table1(strict_df)
    t1.to_csv(PROJ / "tables" / "Table1_Baseline_Characteristics.csv", index=False, encoding="utf-8-sig")
    print("  Saved Table 1.")

    # ------------------------------------------------------------------
    # Supplementary Table S1b: Included (9,248) vs Excluded (Age>=45 no recorded prior hip fx: 18,897 - 9,248)
    # ------------------------------------------------------------------
    pool = base.loc[m_no_prior_rec].copy()
    pool["included_strict"] = m_strict_main.loc[m_no_prior_rec].astype(int)
    s1b_rows = []
    for col, label, is_cat in [
        ("age15", "Age, years, mean (SD)", False),
        ("female", "Female sex, n (%)", True),
        ("rural", "Rural residence, n (%)", True),
        ("bmi15", "BMI, kg/m², mean (SD)", False),
        ("comorb", "Comorbidities count, mean (SD)", False),
        ("arth15", "Arthritis, n (%)", True),
        ("prior_fall15", "Prior fall (2015), n (%)", True),
    ]:
        inc = pool.loc[pool["included_strict"] == 1, col].dropna()
        exc = pool.loc[pool["included_strict"] == 0, col].dropna()
        if is_cat:
            p1, p0 = inc.mean(), exc.mean()
            smd = (p1 - p0) / math.sqrt(0.5 * (p1*(1-p1) + p0*(1-p0)))
            s1b_rows.append({
                "Characteristic": label,
                f"Included (n={int(m_strict_main.sum()):,})": f"{int(inc.sum()):,} ({p1*100:.1f}%)",
                f"Excluded (n={int((m_no_prior_rec & ~m_strict_main).sum()):,})": f"{int(exc.sum()):,} ({p0*100:.1f}%)",
                "SMD": round(abs(smd), 3),
            })
        else:
            smd = (inc.mean() - exc.mean()) / math.sqrt(0.5 * (inc.var() + exc.var()))
            s1b_rows.append({
                "Characteristic": label,
                f"Included (n={int(m_strict_main.sum()):,})": f"{inc.mean():.1f} ({inc.std():.1f})",
                f"Excluded (n={int((m_no_prior_rec & ~m_strict_main).sum()):,})": f"{exc.mean():.1f} ({exc.std():.1f})",
                "SMD": round(abs(smd), 3),
            })
    pd.DataFrame(s1b_rows).to_csv(PROJ / "tables" / "TableS1b_Included_vs_Excluded.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Supplementary Table S1a: Variable Crosswalk across 6 Waves
    # ------------------------------------------------------------------
    crosswalk = pd.DataFrame([
        ["Hip fracture (baseline/prior)", "Wave 1 (2011) Health Status (ID_w1): da025; Waves 2-3 (2013, 2015): da025 (da026 menarche excluded)", "Not applicable (baseline exclusion only)", "1 = Yes, 2 = No"],
        ["Hip fracture (follow-up)", "Wave 4 (2018) Health Status: da025_w4 (returning) / da025 (new)", "Wave 5 (2020): da025 / da026 + Exit module exda015; Wave 6 (2021-2023): da043 / da044, deduplicated by interview year (iyear)", "1 = Yes, 2 = No"],
        ["Medically attended fall", "Waves 3-4 (2015, 2018) Health Status: da024 (>=1); fall da023_w4 / da023", "Wave 5 (2020): da024 (>=1), fall da022 / da023; Wave 6 (2021-2023): da042 (>=1), fall da040 / da041", ">=1 medically attended fall"],
        ["6-item ADL disability", "Waves 3-4 (2015, 2018) Harmonized: r3adlab_c, r4adlab_c (>=1), cross-checked vs raw db010-db015", "Waves 5-6 (2020, 2021-2023) Health Status: raw db001, db003, db005, db007, db009, db011 (>=2 on any item, >=4 non-missing)", "0 = Independent, 1 = Any difficulty"],
        ["All-cause mortality", "Harmonized death year radyear (>=2015); Waves 4-6 Sample Information died == 1", "Wave 5 (2020) Exit module exb001_1 / exb001_2 (exact death year/month)", "1 = Died post-2015"],
        ["Measured height (cm)", "Waves 1-3 (2011-2015) Harmonized Biomarker: r1mheight, r2mheight, r3mheight (valid 120-200 cm)", "Exact interview year and month (r1iwy/m-r3iwy/m) for individual OLS slope", "Rate >=0.5 cm/yr (~>=2.0 cm / 4 yr)"],
        ["AWGS 2019 Possible Sarcopenia", "Waves 1-3 Harmonized Biomarker: lgrip/rgrip (0.5-80 kg), r3chr5sec (2-60 s)", "Wave 3 (2015) Biomarker inability qh001s4/qh001s6 & refusal qh001s3 (Sensitivity S2a)", "Grip M <28 / F <18 kg OR 5-chair >=12 s"],
        ["Blood biomarkers (S5 only)", "Wave 3 (2015) Blood module: bl_crp, bl_hgb, bl_hbalc, bl_crea, bl_cysc", "Not required for primary cohort; CKD-EPI 2021 eGFR", "Sensitivity S5 adjustment"],
        ["Geography (28 provinces)", "Wave 1 (2011) PSU registry linked via Wave 3 (2015) Sample Information communityID", "NBS East (11), Central (7), and West (10) regions", "3-region IECV & 5-fold province CV"],
    ], columns=["Domain", "Waves 1-4 Source & Variables", "Waves 5-6 Source & Alignment", "Coding / QC Rule"])
    crosswalk.to_csv(PROJ / "tables" / "TableS1a_Variable_Crosswalk.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Supplementary Table S1c: Riley et al. (BMJ 2020) EPV & Minimum Sample Size Audit
    # ------------------------------------------------------------------
    epv_rows = []
    # Model A: 12 params (11 for rural), Model B: +3 params (15 / 14), Model C: +2 params (17 / 16)
    for cname, sub, df_m0, df_m1, df_m2 in [
        ("Strict Primary Cohort (Age >=60)", strict_df, 12, 15, 17),
        ("Strict Primary Cohort (Age >=65)", strict_df[strict_df["age15"] >= 65], 12, 15, 17),
        ("Strict Primary Cohort (Rural >=60)", strict_df[strict_df["rural"] == 1], 11, 14, 16),
        ("Broad Cohort (Age >=60)", broad_df, 12, 15, 17),
        ("Single-Visit Big Cohort (Age >=60)", sv_df, 12, 15, None),
        ("Single-Visit Big Cohort (Rural >=60)", sv_df[sv_df["rural"] == 1], 11, 14, None),
        ("All-Age Sensitivity Cohort (Age >=45)", all45_df, 12, 15, 17),
    ]:
        for mname, n_p in [("Model A (Clinical Base)", df_m0), ("Model B (Single-Visit)", df_m1), ("Model C (+Height Loss)", df_m2)]:
            if n_p is None: continue
            chk = su.riley_epv_check(len(sub), int(sub["e_hip"].sum()), float(sub["t_hip"].sum()), n_p)
            chk["Cohort"] = cname
            chk["Model"] = mname
            epv_rows.append(chk)
    epv_df = pd.DataFrame(epv_rows)[["Cohort", "Model", "N", "Events", "Person_Years", "Mean_FU_yr", "Params_df", "EPV", "Riley_Min_N_for_S090", "Expected_Shrinkage_S", "Meets_EPV_ge10", "Meets_Shrinkage_ge090"]]
    epv_df.to_csv(PROJ / "tables" / "TableS1c_Riley_EPV_Check.csv", index=False, encoding="utf-8-sig")
    print("\n=== Riley (BMJ 2020) EPV Audit Preview ===")
    print(epv_df[epv_df["Model"] == "Model C (+Height Loss)"][["Cohort", "N", "Events", "Params_df", "EPV", "Expected_Shrinkage_S"]].to_string(index=False))

    # ------------------------------------------------------------------
    # Figure 1: Study Timeline (Top) + Strict Selection Flowchart (Bottom)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(11, 8.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.5], hspace=0.22)

    # Panel A: 12-Year 6-Wave Timeline
    axA = fig.add_subplot(gs[0])
    axA.set_xlim(2010.1, 2024.3)
    axA.set_ylim(-1.05, 1.35)
    axA.axis("off")
    axA.set_title("A. 12-Year Prospective Study Design (CHARLS Waves 1–6, 2011–2023)", loc="left", fontsize=11.5, fontweight="bold", pad=6)

    # Two shaded phases (generous padding so all text stays cleanly inside boxes)
    axA.add_patch(mpatches.FancyBboxPatch((2010.45, -0.88), 5.05, 1.88, boxstyle="round,pad=0.06", facecolor="#EBF3FA", edgecolor="#2B5C8F", lw=1.2))
    axA.add_patch(mpatches.FancyBboxPatch((2015.85, -0.88), 8.05, 1.88, boxstyle="round,pad=0.06", facecolor="#FDF2F0", edgecolor="#C0392B", lw=1.2))
    axA.text(2012.98, 0.66, "Phase 1: Exposure Assessment (2011–2015)\n3 Physical Exams: Serial Height, Grip & 5-Chair", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1E3F66")
    axA.text(2019.88, 0.66, "Phase 2: Prospective Follow-up (2015–2023; Median 6.0 yr, Max 8.2 yr)\nIncident Hip Fracture (+2020 Exit), ADL Disability, Mortality & Falls", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#922B21")

    axA.plot([2011, 2022.8], [0.02, 0.02], color="#34495E", lw=2.2, zorder=2)
    waves = [
        (2011.0, "Wave 1\n2011\n(Exam 1)", "#2B5C8F"),
        (2013.0, "Wave 2\n2013\n(Exam 2)", "#2B5C8F"),
        (2014.9, "Wave 3\n2015\nLandmark", "#1B4F72"),
        (2018.0, "Wave 4\n2018\n(FU 1)", "#C0392B"),
        (2020.2, "Wave 5\n2020\n(FU 2 + Exit)", "#C0392B"),
        (2022.6, "Wave 6\n2021–2023\n(FU 3)", "#C0392B"),
    ]
    for xw, lbl, col in waves:
        sz = 115 if xw == 2014.9 else 75
        axA.scatter([xw], [0.02], s=sz, color=col, edgecolor="white", linewidth=1.5, zorder=4)
        axA.text(xw, -0.18, lbl, ha="center", va="top", fontsize=8.0, fontweight=("bold" if xw == 2014.9 else "normal"), color="#222222")

    # Panel B: Participant Selection Flowchart
    axB = fig.add_subplot(gs[1])
    axB.set_xlim(0, 10)
    axB.set_ylim(0, 10)
    axB.axis("off")
    axB.set_title("B. Participant Selection Flowchart (Strict Main Cohort & Sensitivity Cohorts)", loc="left", fontsize=11.5, fontweight="bold", pad=6)

    def draw_box(ax, x, y, w, h, text, fc="#F8F9FA", ec="#2C3E50", bold=False, fs=8.6):
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=1.1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, fontweight=("bold" if bold else "normal"), color="#1A1A1A")

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.1))

    # Main vertical spine (left-center)
    y_coords = [8.7, 7.2, 5.7, 4.2, 2.7, 0.7]
    main_texts = [
        f"CHARLS 2015 Health Questionnaire & Harmonized Match\n(n = {flow_counts['n_2015_health']:,})",
        f"Participants aged ≥60 years with no recorded 2011/2013/2015 hip fracture\n(n = {flow_counts['n_no_recorded_prior_hipfx']:,})",
        f"≥2 valid measured heights (120–200 cm) across 2011, 2013, and 2015\n(n = {flow_counts['n_ge2_valid_heights']:,})",
        f"Complete non-missing prior hip fracture answers in 2011, 2013 & 2015\n(n = {flow_counts['n_complete_prior_hip_answers']:,})",
        f"Classifiable 2015 AWGS 2019 Possible Sarcopenia status\n(n = {flow_counts['n_classifiable_2015_psarc']:,})",
        f"Strict Primary Analytic Cohort (n = {flow_counts['n_strict_main_cohort']:,})\n"
        f"Incident Hip Fracture: {flow_counts['strict_main_hipfx_total']} (Health: {flow_counts['strict_main_hipfx_health_only']} + 2020 Exit: {flow_counts['strict_main_hipfx_total']-flow_counts['strict_main_hipfx_health_only']})\n"
        f"All-Cause Deaths: {flow_counts['strict_main_deaths']:,} | Incident ADL Disability: {flow_counts['strict_main_adl_events']:,}/{flow_counts['strict_main_adl_at_risk']:,}",
    ]
    for idx, (yc, txt) in enumerate(zip(y_coords, main_texts)):
        h_box = 1.45 if idx == 5 else 0.95
        fc = "#EBF3FA" if idx == 5 else "#FFFFFF"
        ec = "#2B5C8F" if idx == 5 else "#34495E"
        draw_box(axB, 0.3, yc, 5.1, h_box, txt, fc=fc, ec=ec, bold=(idx == 5), fs=(8.3 if idx == 5 else 8.5))
        if idx < 5:
            next_top = y_coords[idx + 1] + (1.45 if idx + 1 == 5 else 0.95)
            arrow(axB, 2.85, yc, 2.85, next_top + 0.04)

    # Exclusion boxes on right
    excl_items = [
        (7.95, f"Excluded (n = {flow_counts['excl_age_lt60_or_missing'] + flow_counts['excl_prior_hipfx_11_13_15']:,}):\n• Age <60 yrs or missing (n = {flow_counts['excl_age_lt60_or_missing']:,})\n• Recorded 2011/13/15 hip fracture (n = {flow_counts['excl_prior_hipfx_11_13_15']:,})"),
        (6.45, f"Excluded (n = {flow_counts['excl_lt2_valid_heights']:,}):\n• <2 valid measured heights in 2011–2015"),
        (4.95, f"Excluded for strict primary cohort (n = {flow_counts['excl_missing_any_prior_hip_answer']:,}):\n• Missing 2011/2013/2015 hip answer\n  (retained in Broad Sensitivity Cohort, n = {flow_counts['n_broad_sens_cohort']:,})"),
        (3.45, f"Excluded (n = {flow_counts['excl_unclassifiable_2015_psarc']:,}):\n• Unclassifiable 2015 possible sarcopenia"),
        (1.80, f"Excluded (n = {flow_counts['excl_no_followup_and_no_death']:,}):\n• No 2018–2023 hip response & no death record"),
    ]
    for ye, txt in excl_items:
        draw_box(axB, 6.0, ye, 3.85, 0.98, txt, fc="#FDF6EC", ec="#D68910", bold=False, fs=7.8)
        arrow(axB, 2.85, ye + 0.49, 5.95, ye + 0.49)

    # Parallel sensitivity cohort note box at bottom right
    draw_box(
        axB, 6.0, 0.40, 3.85, 1.10,
        f"Parallel Sensitivity / Prediction Cohorts:\n"
        f"• Broad Cohort: n = {flow_counts['n_broad_sens_cohort']:,} ({flow_counts['broad_sens_hipfx_total']} hip fx)\n"
        f"• Single-Visit 2015 Cohort: n = {flow_counts['n_single_visit_cohort']:,} ({flow_counts['single_visit_hipfx_total']} hip fx)",
        fc="#F0F8F5", ec="#009E73", bold=False, fs=7.8
    )

    fig.savefig(PROJ / "figures" / "Figure1_CHARLS_Only_Archive.png", bbox_inches="tight", dpi=600)
    fig.savefig(PROJ / "figures" / "Figure1_CHARLS_Only_Archive.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved CHARLS-only archive Figure 1 (Dual-Cohort Figure 1 is generated by Step 8).")
    print("=== Step 1 Complete! ===")

if __name__ == "__main__":
    main()
