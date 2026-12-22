from __future__ import annotations
from pathlib import Path
"""Export exact frozen TRIPOD Type 3 model parameters (CHARLS >=60 derivation -> ELSA W4 external validation)
to a transparent, self-contained JSON specification (TRIPOD Item 15a) for the standalone HTML risk prototype.

Outputs:
  - frozen_model_parameters.json (aggregate parameters only; ZERO individual-level participant data)
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

PROJ = os.environ.get("STUDY_ROOT", str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, os.path.join(PROJ, "scripts"))
sys.path.insert(0, os.path.join(PROJ, "elsa_validation", "scripts"))

import survival_utils as su  # noqa: E402
from importlib import import_module

mod3 = import_module("03_charls_to_elsa_external_prediction")

OUT_DIR = os.path.join(PROJ, "github_release_package", "model")
os.makedirs(OUT_DIR, exist_ok=True)


def export_model_spec(tr_df: pd.DataFrame, ex_df: pd.DataFrame, cols: list[str], model_type: str) -> dict:
    tr = tr_df[cols + ["time", "event", "status_cr"]].copy()
    ex = ex_df[cols + ["time", "event", "status_cr"]].copy()

    meds = tr[cols].median()
    tr[cols] = tr[cols].fillna(meds)
    ex[cols] = ex[cols].fillna(meds)
    mu = tr[cols].mean()
    sd = tr[cols].std().replace(0, 1.0)

    tr_s = tr.copy()
    tr_s[cols] = (tr[cols] - mu) / sd
    ex_s = ex.copy()
    ex_s[cols] = (ex[cols] - mu) / sd

    pen = 0.0 if model_type == "cox" else 0.002
    l1 = 0.0 if model_type == "cox" else 0.5
    cph1 = CoxPHFitter(penalizer=pen, l1_ratio=l1)
    cph1.fit(tr_s[cols + ["time", "event"]], duration_col="time", event_col="event")
    beta1 = cph1.params_.reindex(cols).to_numpy(float)

    # Cause 2 (competing all-cause death) strictly on CHARLS
    t_tr = tr["time"].to_numpy(float)
    s_tr = tr["status_cr"].to_numpy(int)
    e1_tr = (s_tr == 1).astype(float)
    e2_tr = (s_tr == 2).astype(float)
    cph2 = CoxPHFitter(penalizer=0.002)
    df2 = tr_s[cols].copy()
    df2["time"] = t_tr
    df2["e2"] = e2_tr
    cph2.fit(df2, duration_col="time", event_col="e2")
    beta2 = cph2.params_.reindex(cols).to_numpy(float)

    lp1_tr = tr_s[cols].to_numpy(float) @ beta1
    lp2_tr = tr_s[cols].to_numpy(float) @ beta2
    lp1_ex = ex_s[cols].to_numpy(float) @ beta1

    t_ex = ex["time"].to_numpy(float)
    e_ex = ex["event"].to_numpy(float)

    # Scalar 6-year cause-specific Breslow baseline hazards
    h0_charls_6yr = mod3.breslow_h0_at(t_tr, tr["event"].to_numpy(float), lp1_tr, 6.0)
    h0_elsa_6yr = mod3.breslow_h0_at(t_ex, e_ex, lp1_ex, 6.0)
    h0_elsa_10yr = mod3.breslow_h0_at(t_ex, e_ex, lp1_ex, 10.0)

    # Exact CHARLS competing-risk baseline hazard increments up to 6.0 years
    exp1_tr = np.exp(np.clip(lp1_tr, -10.0, 10.0))
    exp2_tr = np.exp(np.clip(lp2_tr, -10.0, 10.0))
    uniq_t = np.sort(np.unique(t_tr[((s_tr == 1) | (s_tr == 2)) & (t_tr <= 6.0)]))
    cr_steps = []
    for ut in uniq_t:
        d1 = float(np.sum((t_tr == ut) & (s_tr == 1)))
        d2 = float(np.sum((t_tr == ut) & (s_tr == 2)))
        rs1 = float(np.sum(exp1_tr[t_tr >= ut]))
        rs2 = float(np.sum(exp2_tr[t_tr >= ut]))
        dh0_1 = (d1 / rs1) if (d1 > 0 and rs1 > 0) else 0.0
        dh0_2 = (d2 / rs2) if (d2 > 0 and rs2 > 0) else 0.0
        cr_steps.append([round(dh0_1, 10), round(dh0_2, 10)])

    # Empirical LP percentile reference grid (aggregate quantiles only)
    pct_grid = [0, 5, 10, 20, 30, 40, 50, 60, 70, 75, 80, 85, 90, 95, 99, 100]
    charls_lp_quantiles = {str(p): float(np.percentile(lp1_tr, p)) for p in pct_grid}
    elsa_lp_quantiles = {str(p): float(np.percentile(lp1_ex, p)) for p in pct_grid}

    # Exact verification on 3 synthetic clinical vignettes (NO real participant rows!)
    vignettes = [
        {
            "id": "high_risk_normal_bmi_dual",
            "age": 74.0, "female": 1.0, "rural": 1.0, "educ_hi": 0.0, "married": 0.0,
            "bmi": 21.2, "base_ht": 156.0, "n_chron": 2.0, "arthr": 1.0, "fall_bl": 1.0,
            "pain": 1.0, "sight_poor": 1.0, "smoke": 0.0, "drink": 0.0,
            "grip_max": 14.5, "chair_sec": 15.2, "ps": 1.0,
            "hl_slope": 0.75, "hl_05": 1.0, "g_both": 1.0,
        },
        {
            "id": "moderate_risk_ps_only",
            "age": 69.0, "female": 1.0, "rural": 0.0, "educ_hi": 1.0, "married": 1.0,
            "bmi": 23.5, "base_ht": 159.0, "n_chron": 1.0, "arthr": 1.0, "fall_bl": 0.0,
            "pain": 1.0, "sight_poor": 0.0, "smoke": 0.0, "drink": 0.0,
            "grip_max": 17.0, "chair_sec": 12.8, "ps": 1.0,
            "hl_slope": 0.15, "hl_05": 0.0, "g_both": 0.0,
        },
        {
            "id": "low_risk_neither",
            "age": 63.0, "female": 0.0, "rural": 0.0, "educ_hi": 1.0, "married": 1.0,
            "bmi": 24.8, "base_ht": 170.0, "n_chron": 0.0, "arthr": 0.0, "fall_bl": 0.0,
            "pain": 0.0, "sight_poor": 0.0, "smoke": 0.0, "drink": 0.0,
            "grip_max": 36.0, "chair_sec": 8.2, "ps": 0.0,
            "hl_slope": 0.05, "hl_05": 0.0, "g_both": 0.0,
        },
    ]

    def eval_vignette(v: dict) -> dict:
        x_s = np.array([(v[c] - float(mu[c])) / float(sd[c]) for c in cols], dtype=float)
        lp1 = float(x_s @ beta1)
        lp2 = float(x_s @ beta2)
        e1 = float(np.exp(np.clip(lp1, -10.0, 10.0)))
        e2 = float(np.exp(np.clip(lp2, -10.0, 10.0)))
        p6_charls_cs = float(1.0 - np.exp(-h0_charls_6yr * e1))
        p6_elsa_step2 = float(1.0 - np.exp(-h0_elsa_6yr * e1))
        p10_elsa_step2 = float(1.0 - np.exp(-h0_elsa_10yr * e1))
        # Exact CHARLS 6-year competing-risk CIF
        H1, H2, cif1 = 0.0, 0.0, 0.0
        for dh0_1, dh0_2 in cr_steps:
            dh1 = dh0_1 * e1
            dh2 = dh0_2 * e2
            if dh0_1 > 0:
                cif1 += float(np.exp(-(H1 + H2))) * dh1
            H1 += dh1
            H2 += dh2
        return {
            "id": v["id"],
            "lp1": round(lp1, 8),
            "p6_charls_cif_pct": round(100.0 * cif1, 6),
            "p6_charls_cs_pct": round(100.0 * p6_charls_cs, 6),
            "p6_elsa_step2_pct": round(100.0 * p6_elsa_step2, 6),
            "p10_elsa_step2_pct": round(100.0 * p10_elsa_step2, 6),
        }

    return {
        "model_type": model_type,
        "penalizer": pen,
        "l1_ratio": l1,
        "features": cols,
        "train_medians": {c: float(meds[c]) for c in cols},
        "train_means": {c: float(mu[c]) for c in cols},
        "train_sds": {c: float(sd[c]) for c in cols},
        "beta_hip_standardized": {c: float(b) for c, b in zip(cols, beta1)},
        "beta_death_standardized": {c: float(b) for c, b in zip(cols, beta2)},
        "baseline_hazards": {
            "H0_charls_6yr_cause_specific": float(h0_charls_6yr),
            "H0_elsa_6yr_recalibrated_cause_specific": float(h0_elsa_6yr),
            "H0_elsa_10yr_recalibrated_cause_specific": float(h0_elsa_10yr),
        },
        "charls_6yr_cr_baseline_steps_dh1_dh2": cr_steps,
        "lp_quantiles": {
            "charls_age60": charls_lp_quantiles,
            "elsa_w4_awgs": elsa_lp_quantiles,
        },
        "verification_vignettes": [eval_vignette(v) for v in vignettes],
    }


def main():
    ch_60 = mod3.load_harmonized_charls(mod3.CHARLS_CSV)
    ex_awgs = mod3.load_harmonized_elsa("w4_4yr", "ps_awgs")

    payload = {
        "schema_version": "1.0.0",
        "study": {
            "title": "Longitudinal Measured Height Loss and Possible Sarcopenia for Hip Fracture Risk Stratification in Older Adults: A Cross-National Prospective Study Across China (CHARLS) and the United Kingdom (ELSA)",
            "derivation_cohort": "CHARLS Primary Older-Adult Cohort (Age >=60, N=5,479, 175 incident hip fractures, median follow-up 6.00 yr)",
            "external_validation_cohort": "ELSA Wave 4 Primary External Validation Cohort (Age >=60, N=3,879, 163 incident hip fractures, median follow-up 10.00 yr)",
            "tripod_classification": "TRIPOD Type 3 (Development + Independent External Validation with Two-Step Baseline Recalibration)",
            "intended_use": "Research, reproducibility audit, and primary-care triage prototype ONLY. Not a certified medical device. Local baseline-hazard recalibration is required before absolute probability estimation in new populations.",
        },
        "phenotype_summary_metrics": {
            "china_charls_both_cox_ahr": "2.62 (95% CI 1.62–4.23, P < 0.0001)",
            "china_charls_both_fg_shr": "2.33 (95% CI 1.41–3.85, P = 0.0009)",
            "china_bmi_lt24_ahr": "4.02 (95% CI 2.28–7.07, P for interaction = 0.003)",
            "china_normal_bmi_185_24_ahr": "4.21 (95% CI 2.28–7.78, P for interaction = 0.009)",
            "uk_elsa_both_cox_ahr": "2.36 (95% CI 1.29–4.30, P = 0.005)",
            "uk_elsa_no_known_osteo_ahr": "2.56 (95% CI 1.35–4.85, P = 0.004)",
            "uk_elsa_bmi_ge25_ahr": "2.64 (95% CI 1.28–5.48, P = 0.009)",
            "pooled_china_uk_hip_fracture_ahr": "2.51 (95% CI 1.73–3.66, P < 0.0001, I2 = 0.0%)",
            "pooled_china_uk_mortality_ahr": "1.88 (95% CI 1.54–2.30, P < 0.0001, I2 = 0.0%)",
            "pooled_china_uk_falls_ahr": "1.11 (95% CI 0.92–1.34, P = 0.288, I2 = 0.0%)",
        },
        "models": {
            "enet_model_c": export_model_spec(ch_60, ex_awgs, mod3.M2_COLS, "enet"),
            "cox_model_c": export_model_spec(ch_60, ex_awgs, mod3.M2_COLS, "cox"),
        },
    }

    out_path = os.path.join(OUT_DIR, "frozen_model_parameters.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Exported frozen model parameters to: {out_path}")
    for mk in ("enet_model_c", "cox_model_c"):
        print(f"\n[{mk}] Baseline hazards:", payload["models"][mk]["baseline_hazards"])
        print(f"[{mk}] Verification vignettes:")
        for vv in payload["models"][mk]["verification_vignettes"]:
            print("  ", vv)


if __name__ == "__main__":
    main()
