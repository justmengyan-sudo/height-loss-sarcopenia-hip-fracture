from __future__ import annotations
from pathlib import Path
"""Build the zero-dependency standalone bilingual HTML risk-stratification prototype (index.html)
by embedding the exact locked frozen_model_parameters.json (TRIPOD Item 15a).
Works both offline via double-click (file://) and hosted live on GitHub Pages.
"""
import json
import os

PKG_DIR = str(Path(__file__).resolve().parents[1])
JSON_PATH = os.path.join(PKG_DIR, "model", "frozen_model_parameters.json")
OUT_HTML = os.path.join(PKG_DIR, "index.html")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    params = json.load(f)

params_js = json.dumps(params, ensure_ascii=False, separators=(",", ":"))

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Hip Fracture Bedside Triage &amp; TRIPOD Type 3 Prototype (CHARLS → ELSA)</title>
<style>
  :root {
    --navy: #0f2942;
    --navy-light: #1e4268;
    --accent: #2b5c8f;
    --crimson: #b91c1c;
    --crimson-bg: #fef2f2;
    --crimson-bd: #fecaca;
    --amber: #b45309;
    --amber-bg: #fffbeb;
    --amber-bd: #fde68a;
    --teal: #0f766e;
    --teal-bg: #f0fdfa;
    --teal-bd: #99f6e4;
    --slate-900: #0f172a;
    --slate-700: #334155;
    --slate-600: #475569;
    --slate-500: #64748b;
    --slate-300: #cbd5e1;
    --slate-200: #e2e8f0;
    --slate-100: #f1f5f9;
    --slate-50: #f8fafc;
    --white: #ffffff;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "PingFang SC", "Microsoft YaHei", sans-serif;
    color: var(--slate-900);
    background: var(--slate-100);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-light) 100%);
    color: var(--white);
    padding: 22px 24px 20px;
    border-bottom: 3px solid #c0392b;
  }
  .header-inner {
    max-width: 1240px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 14px;
  }
  .badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
  }
  .pill {
    display: inline-block;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.3px;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.24);
    color: #f8fafc;
  }
  .pill-warn {
    background: rgba(251, 191, 36, 0.22);
    border-color: rgba(251, 191, 36, 0.55);
    color: #fef3c7;
  }
  h1 {
    margin: 0 0 6px;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.2px;
  }
  .subtitle {
    margin: 0;
    font-size: 13.5px;
    color: #cbd5e1;
    max-width: 820px;
  }
  .lang-switch {
    display: flex;
    gap: 6px;
    background: rgba(15, 23, 42, 0.35);
    padding: 4px;
    border-radius: 8px;
    border: 1px solid rgba(255,255,255,0.18);
  }
  .lang-btn {
    border: none;
    background: transparent;
    color: #e2e8f0;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
  }
  .lang-btn.active {
    background: var(--white);
    color: var(--navy);
  }
  .container {
    max-width: 1240px;
    margin: 18px auto 36px;
    padding: 0 18px;
  }
  .notice-bar {
    background: var(--amber-bg);
    border: 1px solid var(--amber-bd);
    border-left: 4px solid var(--amber);
    border-radius: 8px;
    padding: 11px 14px;
    font-size: 12.8px;
    color: #78350f;
    margin-bottom: 16px;
  }
  .vignette-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 16px;
    background: var(--white);
    padding: 10px 14px;
    border-radius: var(--radius);
    border: 1px solid var(--slate-200);
  }
  .vignette-label {
    font-size: 12.5px;
    font-weight: 700;
    color: var(--slate-700);
    margin-right: 4px;
  }
  .vbtn {
    border: 1px solid var(--slate-300);
    background: var(--slate-50);
    color: var(--navy);
    padding: 5px 11px;
    border-radius: 6px;
    font-size: 12.3px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
  }
  .vbtn:hover { background: #e0ecf8; border-color: var(--accent); }
  .vbtn.active-vig {
    background: var(--navy);
    border-color: var(--navy);
    color: var(--white);
    box-shadow: 0 1px 4px rgba(15, 41, 66, 0.25);
  }
  .vbtn.active-vig:hover { background: var(--navy-light); }
  .grid-main {
    display: grid;
    grid-template-columns: 1.08fr 0.92fr;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 960px) {
    .grid-main { grid-template-columns: 1fr; }
  }
  .thresh-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .thresh-badge {
    display: inline-block;
    background: var(--navy);
    color: var(--white);
    font-size: 13px;
    font-weight: 800;
    padding: 2px 9px;
    border-radius: 6px;
    font-variant-numeric: tabular-nums;
  }
  .slider-ticks {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--slate-600);
    font-weight: 600;
    margin-top: 2px;
    padding: 0 2px;
  }
  .action-bar {
    display: flex;
    gap: 10px;
    margin-top: 14px;
  }
  .btn-calc {
    flex: 1;
    border: none;
    background: linear-gradient(135deg, #c0392b 0%, #991b1b 100%);
    color: var(--white);
    font-size: 14.5px;
    font-weight: 700;
    padding: 11px 16px;
    border-radius: 8px;
    cursor: pointer;
    box-shadow: 0 2px 6px rgba(185, 28, 28, 0.28);
    transition: transform 0.1s, filter 0.15s;
  }
  .btn-calc:hover { filter: brightness(1.06); }
  .btn-calc:active { transform: translateY(1px); }
  .btn-reset {
    border: 1px solid var(--slate-300);
    background: var(--slate-50);
    color: var(--slate-700);
    font-size: 13.5px;
    font-weight: 600;
    padding: 11px 14px;
    border-radius: 8px;
    cursor: pointer;
  }
  .btn-reset:hover { background: var(--slate-200); }
  @keyframes pulseRing {
    0% { box-shadow: 0 0 0 0 rgba(192, 57, 43, 0.45); }
    100% { box-shadow: 0 0 0 12px rgba(192, 57, 43, 0); }
  }
  .flash-result { animation: pulseRing 0.65s ease-out; }
  .card {
    background: var(--white);
    border: 1px solid var(--slate-200);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 16px;
  }
  .card-title {
    margin: 0 0 12px;
    font-size: 15px;
    font-weight: 700;
    color: var(--navy);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--slate-200);
  }
  .step-tag {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 4px;
    background: #e0ecf8;
    color: var(--navy);
  }
  .form-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 11px 14px;
  }
  @media (max-width: 560px) {
    .form-grid { grid-template-columns: 1fr; }
  }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field-full { grid-column: 1 / -1; }
  label {
    font-size: 12.2px;
    font-weight: 600;
    color: var(--slate-700);
  }
  .hint {
    font-size: 11.2px;
    color: var(--slate-500);
    font-weight: 400;
  }
  input[type="number"], select {
    width: 100%;
    padding: 7px 10px;
    border: 1px solid var(--slate-300);
    border-radius: 6px;
    font-size: 13.5px;
    color: var(--slate-900);
    background: var(--white);
  }
  input[type="number"]:focus, select:focus {
    outline: none;
    border-color: var(--accent);
    box-shadow: 0 0 0 2px rgba(43, 92, 143, 0.14);
  }
  .derived-strip {
    margin-top: 10px;
    padding: 9px 12px;
    border-radius: 7px;
    background: var(--slate-50);
    border: 1px solid var(--slate-200);
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12.5px;
    color: var(--slate-700);
  }
  .derived-strip strong { color: var(--navy); }
  .check-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px 12px;
    margin-top: 6px;
  }
  .check-item {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12.8px;
    color: var(--slate-700);
    cursor: pointer;
    user-select: none;
  }
  .check-item input { width: 15px; height: 15px; accent-color: var(--accent); cursor: pointer; }
  .phenotype-box {
    border-radius: 9px;
    padding: 15px 16px;
    border: 1.5px solid var(--slate-200);
    margin-bottom: 12px;
  }
  .pheno-both { background: var(--crimson-bg); border-color: var(--crimson-bd); }
  .pheno-single { background: var(--amber-bg); border-color: var(--amber-bd); }
  .pheno-neither { background: var(--teal-bg); border-color: var(--teal-bd); }
  .pheno-empty { background: var(--slate-50); border-color: var(--slate-300); }
  .pheno-empty .pheno-name { color: var(--slate-600); }
  .pheno-empty .pheno-pill { background: var(--slate-500); color: var(--white); }
  .verdict-empty { background: var(--slate-50); color: var(--slate-600); border: 1px solid var(--slate-200); }
  .pheno-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .pheno-name {
    font-size: 17px;
    font-weight: 800;
  }
  .pheno-both .pheno-name { color: var(--crimson); }
  .pheno-single .pheno-name { color: var(--amber); }
  .pheno-neither .pheno-name { color: var(--teal); }
  .pheno-pill {
    font-size: 11.8px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
  }
  .pheno-both .pheno-pill { background: var(--crimson); color: var(--white); }
  .pheno-single .pheno-pill { background: var(--amber); color: var(--white); }
  .pheno-neither .pheno-pill { background: var(--teal); color: var(--white); }
  .pheno-desc {
    margin: 8px 0 0;
    font-size: 13px;
    color: var(--slate-700);
  }
  .bmi-alert {
    margin-top: 10px;
    padding: 8px 11px;
    border-radius: 6px;
    background: rgba(185, 28, 28, 0.08);
    border-left: 3px solid var(--crimson);
    font-size: 12.3px;
    color: #7f1d1d;
  }
  .metric-hero {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
    background: #f0f6fc;
    border: 1.5px solid #bfd7ee;
    border-radius: 9px;
    padding: 14px 16px;
    margin-top: 8px;
  }
  .metric-hero-val {
    font-size: 32px;
    font-weight: 800;
    color: var(--navy);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }
  .metric-tier-badge {
    font-size: 12.5px;
    font-weight: 700;
    padding: 5px 11px;
    border-radius: 999px;
    background: var(--navy);
    color: var(--white);
    white-space: nowrap;
  }
  .metric-tier-badge.tier-high { background: var(--crimson); }
  .metric-tier-badge.tier-std { background: var(--teal); }
  details.tripod-details {
    margin-top: 14px;
    background: #f0f6fc;
    border: 1px solid #93c5fd;
    border-radius: 8px;
    padding: 10px 13px;
  }
  details.tripod-details summary {
    font-size: 12.8px;
    font-weight: 700;
    color: var(--navy);
    cursor: pointer;
  }
  .metric-row {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
  }
  .metric-card {
    background: var(--slate-50);
    border: 1px solid var(--slate-200);
    border-radius: 8px;
    padding: 11px 13px;
  }
  .metric-card.primary-card {
    background: #f0f6fc;
    border-color: #bfd7ee;
  }
  .metric-label {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--slate-600);
    margin-bottom: 3px;
  }
  .metric-value {
    font-size: 24px;
    font-weight: 800;
    color: var(--navy);
    line-height: 1.2;
  }
  .metric-sub {
    font-size: 11.5px;
    color: var(--slate-500);
    margin-top: 3px;
  }
  .gauge-wrap {
    margin: 14px 0 10px;
  }
  .gauge-head {
    display: flex;
    justify-content: space-between;
    font-size: 12.2px;
    font-weight: 600;
    margin-bottom: 5px;
  }
  .gauge-track {
    position: relative;
    height: 14px;
    background: linear-gradient(90deg, #10b981 0%, #f59e0b 40%, #ef4444 100%);
    border-radius: 999px;
    overflow: visible;
  }
  .gauge-marker {
    position: absolute;
    top: -4px;
    width: 4px;
    height: 22px;
    background: var(--navy);
    border-radius: 2px;
    transform: translateX(-50%);
    box-shadow: 0 0 0 2px var(--white);
  }
  .gauge-thresh {
    position: absolute;
    top: -6px;
    width: 2px;
    height: 26px;
    background: #111827;
    border-left: 2px dashed #111827;
    transform: translateX(-50%);
  }
  .gauge-scale {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--slate-500);
    margin-top: 5px;
  }
  .triage-verdict {
    margin-top: 10px;
    padding: 10px 12px;
    border-radius: 7px;
    font-size: 12.8px;
    font-weight: 600;
  }
  .verdict-refer { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
  .verdict-watch { background: #f0fdfa; color: #115e59; border: 1px solid #99f6e4; }
  .tripod-box {
    margin-top: 14px;
    background: var(--slate-50);
    border: 1px solid var(--slate-200);
    border-radius: 8px;
    padding: 12px 14px;
  }
  .tripod-title {
    font-size: 12.6px;
    font-weight: 700;
    color: var(--navy);
    margin: 0 0 8px;
  }
  .step-compare {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 8px;
    align-items: center;
  }
  .step-mini {
    background: var(--white);
    border: 1px solid var(--slate-200);
    border-radius: 6px;
    padding: 8px 10px;
    text-align: center;
  }
  .step-mini .v { font-size: 17px; font-weight: 800; color: var(--navy); }
  .step-mini.s2 { border-color: #fca5a5; background: #fff9f9; }
  .step-mini.s2 .v { color: var(--crimson); }
  .arrow-mid { font-size: 18px; font-weight: 800; color: var(--slate-500); }
  details {
    margin-top: 12px;
    background: var(--white);
    border: 1px solid var(--slate-200);
    border-radius: var(--radius);
    padding: 12px 16px;
  }
  summary {
    cursor: pointer;
    font-weight: 700;
    font-size: 13.8px;
    color: var(--navy);
  }
  table.coef-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 10px;
    font-size: 12.2px;
  }
  table.coef-table th, table.coef-table td {
    border-bottom: 1px solid var(--slate-200);
    padding: 6px 8px;
    text-align: left;
  }
  table.coef-table th {
    background: var(--slate-50);
    color: var(--navy);
    font-weight: 700;
  }
  table.coef-table td.num, table.coef-table th.num { text-align: right; font-variant-numeric: tabular-nums; }
  footer {
    max-width: 1240px;
    margin: 0 auto 30px;
    padding: 0 18px;
    font-size: 12px;
    color: var(--slate-500);
    text-align: center;
  }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div>
      <div class="badge-row">
        <span class="pill">TRIPOD Type 3 External Validation</span>
        <span class="pill">CHARLS (China, N = 5,479) → ELSA (UK, N = 3,879)</span>
        <span class="pill pill-warn" data-i18n="badge_proto">Research &amp; Primary-Care Prototype</span>
      </div>
      <h1 data-i18n="title">Hip Fracture Risk Stratification: Measured Height Loss + Possible Sarcopenia</h1>
      <p class="subtitle" data-i18n="subtitle">Zero-radiation bedside phenotype triage and frozen Model C hip fracture risk estimator with live TRIPOD Type 3 two-step external recalibration demo. All calculations execute locally in your browser; zero patient data are transmitted.</p>
    </div>
    <div class="lang-switch">
      <button id="btn-en" class="lang-btn active" type="button" onclick="setLang('en')">English</button>
      <button id="btn-zh" class="lang-btn" type="button" onclick="setLang('zh')">中文</button>
    </div>
  </div>
</header>

<div class="container">
  <div class="notice-bar" data-i18n="disclaimer">
    <strong>Important Methodological &amp; Clinical Disclaimer:</strong> This tool accompanies a peer-reviewed research study and is provided strictly for academic reproducibility, external validation, and primary-care triage illustration — <strong>not</strong> as a certified medical device. Because incremental C-index gains over a strong clinical base model were modest and absolute risk depends on local baseline incidence (Step 1 UK O/E = 0.63 → Step 2 baseline-recalibrated O/E = 0.94), local baseline-hazard recalibration is required prior to clinical absolute-risk use in new populations.
  </div>

  <div class="vignette-bar">
    <span class="vignette-label" data-i18n="vig_label">Illustrative Cases (1-Click Demo):</span>
    <button id="vig_high" class="vbtn active-vig" type="button" onclick="loadVignette('high')" data-i18n="vig_high">Case 1: 74F Dual-Exposed (Normal BMI)</button>
    <button id="vig_mod" class="vbtn" type="button" onclick="loadVignette('mod')" data-i18n="vig_mod">Case 2: 69F Possible Sarcopenia Only</button>
    <button id="vig_low" class="vbtn" type="button" onclick="loadVignette('low')" data-i18n="vig_low">Case 3: 63M Low-Risk Reference</button>
  </div>

  <div class="grid-main">
    <!-- LEFT: INPUTS -->
    <div>
      <div class="card">
        <div class="card-title">
          <span data-i18n="sec1_title">1. Longitudinal Height &amp; Muscle Function (Core Bedside Triage)</span>
          <span class="step-tag" data-i18n="sec1_tag">Zero-Radiation</span>
        </div>
        <div class="form-grid">
          <div class="field">
            <label for="guideline" data-i18n="lbl_guideline">Regional Sarcopenia Guideline</label>
            <select id="guideline" onchange="updateAll()">
              <option id="opt_awgs" value="awgs" selected>AWGS 2019 (Asia: Grip &lt;28/18 kg or Chair ≥12 s)</option>
              <option id="opt_ewgsop2" value="ewgsop2">EWGSOP2 (Europe: Grip &lt;27/16 kg or Chair &gt;15 s)</option>
            </select>
          </div>
          <div class="field">
            <label for="female" data-i18n="lbl_sex">Sex</label>
            <select id="female" onchange="updateAll()">
              <option id="opt_female" value="1" selected>Female</option>
              <option id="opt_male" value="0">Male</option>
            </select>
          </div>
          <div class="field">
            <label for="age" data-i18n="lbl_age">Age (years, ≥60)</label>
            <input id="age" type="number" min="60" max="100" step="1" value="74" oninput="updateAll()" />
          </div>
          <div class="field">
            <label for="bmi" data-i18n="lbl_bmi">Body Mass Index (kg/m²)</label>
            <input id="bmi" type="number" min="13" max="50" step="0.1" value="21.2" oninput="updateAll()" />
          </div>
          <div class="field">
            <label for="base_ht" data-i18n="lbl_ht_prior">Prior Measured Height (cm)</label>
            <input id="base_ht" type="number" min="120" max="210" step="0.1" value="156.0" oninput="updateAll()" />
          </div>
          <div class="field">
            <label for="curr_ht" data-i18n="lbl_ht_curr">Current Measured Height (cm)</label>
            <input id="curr_ht" type="number" min="120" max="210" step="0.1" value="153.0" oninput="updateAll()" />
          </div>
          <div class="field">
            <label for="ht_years" data-i18n="lbl_ht_yrs">Height Measurement Interval (years)</label>
            <input id="ht_years" type="number" min="1" max="10" step="0.5" value="4.0" oninput="updateAll()" />
          </div>
          <div class="field">
            <label for="grip_max" data-i18n="lbl_grip">Maximum Handgrip Strength (kg)</label>
            <input id="grip_max" type="number" min="1" max="80" step="0.5" value="14.5" oninput="updateAll()" />
          </div>
          <div class="field">
            <label for="chair_sec" data-i18n="lbl_chair">5-Time Chair Stand Time (seconds)</label>
            <input id="chair_sec" type="number" min="2" max="60" step="0.1" value="15.2" oninput="updateAll()" />
          </div>
          <div class="field" style="justify-content:flex-end;">
            <label class="check-item" style="margin-top:16px;">
              <input id="unable_chair" type="checkbox" onchange="updateAll()" />
              <span data-i18n="lbl_unable">Unable to complete 5-chair stand (flags PS)</span>
            </label>
          </div>
        </div>
        <div class="derived-strip">
          <span><span data-i18n="der_hl">Annualized Height Loss:</span> <strong id="out_hl_rate">0.75 cm/yr</strong> (<span id="out_hl_flag">HL+</span>)</span>
          <span><span data-i18n="der_ps">Possible Sarcopenia:</span> <strong id="out_ps_flag">PS+</strong></span>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span data-i18n="sec2_title">2. Routine Clinical Baseline Information (Model C Inputs)</span>
          <span class="step-tag">CHARLS &amp; ELSA</span>
        </div>
        <div class="form-grid">
          <div class="field">
            <label for="n_chron" data-i18n="lbl_chron">Chronic Comorbidities Count (0–6)</label>
            <input id="n_chron" type="number" min="0" max="6" step="1" value="2" oninput="updateAll()" />
            <span class="hint" data-i18n="hint_chron">Hypertension, diabetes, cancer, lung disease, heart disease, stroke</span>
          </div>
          <div class="field">
            <label for="rural" data-i18n="lbl_rural">Residence</label>
            <select id="rural" onchange="updateAll()">
              <option id="opt_rural" value="1" selected>Rural</option>
              <option id="opt_urban" value="0">Urban</option>
            </select>
          </div>
        </div>
        <div class="check-grid">
          <label class="check-item"><input id="arthr" type="checkbox" checked onchange="updateAll()" /><span data-i18n="lbl_arthr">Arthritis / Rheumatism</span></label>
          <label class="check-item"><input id="fall_bl" type="checkbox" checked onchange="updateAll()" /><span data-i18n="lbl_fall">Prior Fall History</span></label>
          <label class="check-item"><input id="pain" type="checkbox" checked onchange="updateAll()" /><span data-i18n="lbl_pain">Back / Waist Pain (or Frequent Pain)</span></label>
          <label class="check-item"><input id="sight_poor" type="checkbox" checked onchange="updateAll()" /><span data-i18n="lbl_sight">Poor Vision</span></label>
          <label class="check-item"><input id="educ_hi" type="checkbox" onchange="updateAll()" /><span data-i18n="lbl_educ">Middle School Education or Above</span></label>
          <label class="check-item"><input id="married" type="checkbox" onchange="updateAll()" /><span data-i18n="lbl_married">Married / Partnered</span></label>
          <label class="check-item"><input id="smoke" type="checkbox" onchange="updateAll()" /><span data-i18n="lbl_smoke">Current Smoking</span></label>
          <label class="check-item"><input id="drink" type="checkbox" onchange="updateAll()" /><span data-i18n="lbl_drink">Alcohol Drinking</span></label>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span data-i18n="sec3_title">3. Referral Threshold &amp; Risk Calculation</span>
          <span class="step-tag">Elastic-Net Model C</span>
        </div>
        <div class="form-grid">
          <div class="field field-full">
            <div class="thresh-head">
              <label for="thresh" data-i18n="lbl_thresh">DXA Referral Risk Threshold</label>
              <span id="thresh_val" class="thresh-badge">4.0%</span>
            </div>
            <input id="thresh" type="range" min="2.0" max="6.0" step="0.5" value="4.0" oninput="updateAll()" onchange="updateAll()" />
            <div class="slider-ticks">
              <span>2.0%</span><span>3.0%</span><span>4.0%</span><span>5.0%</span><span>6.0%</span>
            </div>
            <span class="hint" data-i18n="hint_thresh">Evaluated DCA range: 2.0%–6.0% over the 6-year horizon (primary threshold: 4.0%)</span>
          </div>
        </div>
        <div class="action-bar">
          <button id="btn_calc" class="btn-calc" type="button" onclick="calculateAndHighlight()" data-i18n="btn_calc">Calculate Hip Fracture Risk</button>
          <button id="btn_clear" class="btn-reset" type="button" onclick="clearAllInputs()" data-i18n="btn_clear">Clear All</button>
        </div>
      </div>
    </div>

    <!-- RIGHT: OUTPUTS -->
    <div id="results_column">
      <div class="card">
        <div class="card-title">
          <span data-i18n="out1_title">Primary Output: Bedside Phenotype Triage</span>
          <span class="step-tag" data-i18n="out1_tag">Cross-National Evidence</span>
        </div>
        <div id="pheno_box" class="phenotype-box pheno-both">
          <div class="pheno-header">
            <span id="pheno_name" class="pheno-name">Both (Height Loss + Possible Sarcopenia)</span>
            <span id="pheno_pill" class="pheno-pill">HIGH-RISK PHENOTYPE</span>
          </div>
          <p id="pheno_desc" class="pheno-desc"></p>
          <div id="bmi_alert" class="bmi-alert" style="display:none;"></div>
        </div>
        <div style="font-size:12px; color:var(--slate-600);" data-i18n="pheno_foot">
          <strong>Evidence anchor:</strong> China–UK pooled random-effects hip fracture aHR = 2.51 (95% CI 1.73–3.66, P &lt; 0.0001, I² = 0.0%); UK no-known-osteoporosis sensitivity aHR = 2.56 (P = 0.004); pooled all-cause mortality aHR = 1.88 (P &lt; 0.0001).
        </div>
      </div>

      <div id="prob_card" class="card">
        <div class="card-title">
          <span data-i18n="out2_title">Predicted Hip Fracture Risk — Frozen Model C</span>
          <span class="step-tag">CHARLS ≥60</span>
        </div>

        <div class="metric-hero">
          <div>
            <div class="metric-label" data-i18n="m_cn_lbl">Predicted Absolute Risk Probability (P)</div>
            <div id="val_cn_cif" class="metric-hero-val">14.8%</div>
            <div id="sub_cn_pct" class="metric-sub">6-yr competing-risk CIF (CHARLS median FU) | O/E = 0.98 | 97th percentile</div>
          </div>
          <span id="cn_tier_badge" class="metric-tier-badge tier-high">Top 20% High-Risk</span>
        </div>

        <div class="gauge-wrap">
          <div class="gauge-head">
            <span data-i18n="gauge_lbl">Predicted Risk Probability (P) vs. Referral Threshold</span>
            <span id="gauge_text">14.8% vs 4.0% threshold</span>
          </div>
          <div class="gauge-track">
            <div id="gauge_thresh" class="gauge-thresh" style="left:26.7%;"></div>
            <div id="gauge_marker" class="gauge-marker" style="left:98%;"></div>
          </div>
          <div class="gauge-scale">
            <span>0%</span><span>3%</span><span>6%</span><span>9%</span><span>12%</span><span>15%+</span>
          </div>
        </div>

        <div id="triage_verdict" class="triage-verdict verdict-refer"></div>

        <details class="tripod-details">
          <summary data-i18n="tripod_summary">Research Demo (for Peer Reviewers): UK ELSA External Validation &amp; Step 2 Recalibration</summary>
          <div class="step-compare" style="margin-top:10px;">
            <div class="step-mini">
              <div style="font-size:11.2px;color:var(--slate-600);" data-i18n="s1_lbl">Step 1: Frozen CHARLS 6-yr Cox</div>
              <div id="val_step1" class="v">18.7%</div>
              <div style="font-size:11px;color:var(--slate-500);" data-i18n="s1_sub">UK O/E = 0.63 (overestimates)</div>
            </div>
            <div class="arrow-mid">→</div>
            <div class="step-mini s2">
              <div style="font-size:11.2px;color:#991b1b;font-weight:600;" data-i18n="s2_lbl">Step 2: UK Baseline-Recalibrated 6-yr</div>
              <div id="val_step2" class="v">12.9%</div>
              <div id="sub_uk_10" style="font-size:11px;color:#991b1b;">UK O/E = 0.94 | 10-yr: 26.4%</div>
            </div>
          </div>
          <div style="font-size:11.5px;color:var(--slate-500);margin-top:8px;" data-i18n="tripod_note">
            Linear predictor LP = <strong id="out_lp">1.927</strong> (identical in Step 1 &amp; Step 2; only the scalar 6-yr baseline hazard H₀(6) updates from CHARLS to ELSA).
          </div>
        </details>
      </div>
    </div>
  </div>

  <details>
    <summary data-i18n="eq_summary">Inspect Frozen Model Parameters &amp; Baseline Hazards (TRIPOD Item 15a Transparency Table)</summary>
    <p style="font-size:12.4px;color:var(--slate-600);margin:8px 0 4px;" data-i18n="eq_desc">
      All predictors are standardized using CHARLS ≥60 derivation means and SDs: z<sub>j</sub> = (x<sub>j</sub> − μ<sub>j</sub>) / σ<sub>j</sub>, LP = Σ β<sub>j</sub> z<sub>j</sub>. Cause-specific 6-year risk = 1 − exp[−H₀(6) · exp(LP)]. Competing-risk 6-year CIF integrates cause-specific hip fracture and all-cause death hazards across all unique CHARLS event times ≤ 6.0 years.
    </p>
    <div id="h0_summary" style="font-size:12.2px;color:var(--navy);font-weight:600;margin:6px 0 8px;"></div>
    <div style="overflow-x:auto;">
      <table class="coef-table">
        <thead>
          <tr>
            <th data-i18n="th_feat">Feature</th>
            <th class="num" data-i18n="th_mean">CHARLS Mean (μ)</th>
            <th class="num" data-i18n="th_sd">CHARLS SD (σ)</th>
            <th class="num" data-i18n="th_b1">Hip Fracture β (Std.)</th>
            <th class="num" data-i18n="th_b2">Competing Death β (Std.)</th>
          </tr>
        </thead>
        <tbody id="coef_tbody"></tbody>
      </table>
    </div>
  </details>
</div>

<footer>
  <span data-i18n="footer_txt">Open-Source Reproducibility Package (MIT License) · Contains zero individual-level CHARLS or ELSA participant data · All predictions computed client-side from locked aggregate coefficients.</span>
</footer>

<script>
const FROZEN_PARAMS = __FROZEN_PARAMS_JSON__;

const I18N = {
  en: {
    badge_proto: "Research & Primary-Care Prototype",
    title: "Hip Fracture Risk Stratification: Measured Height Loss + Possible Sarcopenia",
    subtitle: "Zero-radiation bedside phenotype triage and frozen Model C hip fracture risk estimator with live TRIPOD Type 3 two-step external recalibration demo. All calculations execute locally in your browser; zero patient data are transmitted.",
    disclaimer: "<strong>Important Methodological &amp; Clinical Disclaimer:</strong> This tool accompanies a peer-reviewed research study and is provided strictly for academic reproducibility, external validation, and primary-care triage illustration — <strong>not</strong> as a certified medical device. Because incremental C-index gains over a strong clinical base model were modest and absolute risk depends on local baseline incidence (Step 1 UK O/E = 0.63 → Step 2 baseline-recalibrated O/E = 0.94), local baseline-hazard recalibration is required prior to clinical absolute-risk use in new populations.",
    vig_label: "Illustrative Cases (1-Click Demo):",
    vig_high: "Case 1: 74F Dual-Exposed (Normal BMI)",
    vig_mod: "Case 2: 69F Possible Sarcopenia Only",
    vig_low: "Case 3: 63M Low-Risk Reference",
    sec1_title: "1. Longitudinal Height & Muscle Function (Core Bedside Triage)",
    sec1_tag: "Zero-Radiation",
    lbl_guideline: "Regional Sarcopenia Guideline",
    lbl_sex: "Sex",
    lbl_age: "Age (years, ≥60)",
    lbl_bmi: "Body Mass Index (kg/m²)",
    lbl_ht_prior: "Prior Measured Height (cm)",
    lbl_ht_curr: "Current Measured Height (cm)",
    lbl_ht_yrs: "Height Measurement Interval (years)",
    lbl_grip: "Maximum Handgrip Strength (kg)",
    lbl_chair: "5-Time Chair Stand Time (seconds)",
    lbl_unable: "Unable to complete 5-chair stand (flags PS)",
    der_hl: "Annualized Height Loss:",
    der_ps: "Possible Sarcopenia:",
    sec2_title: "2. Routine Clinical Baseline Information (Model C Inputs)",
    lbl_chron: "Chronic Comorbidities Count (0–6)",
    hint_chron: "Hypertension, diabetes, cancer, lung disease, heart disease, stroke",
    lbl_rural: "Residence",
    lbl_arthr: "Arthritis / Rheumatism",
    lbl_fall: "Prior Fall History",
    lbl_pain: "Back / Waist Pain (or Frequent Pain)",
    lbl_sight: "Poor Vision",
    lbl_educ: "Middle School Education or Above",
    lbl_married: "Married / Partnered",
    lbl_smoke: "Current Smoking",
    lbl_drink: "Alcohol Drinking",
    sec3_title: "3. Referral Threshold & Risk Calculation",
    lbl_thresh: "DXA Referral Risk Threshold",
    hint_thresh: "Evaluated DCA range: 2.0%–6.0% over the 6-year horizon (primary threshold: 4.0%)",
    btn_calc: "Calculate Hip Fracture Risk",
    btn_clear: "Clear All",
    out1_title: "Primary Output: Bedside Phenotype Triage",
    out1_tag: "Cross-National Evidence",
    pheno_foot: "<strong>Evidence anchor:</strong> China–UK pooled random-effects hip fracture aHR = 2.51 (95% CI 1.73–3.66, P &lt; 0.0001, I² = 0.0%); UK no-known-osteoporosis sensitivity aHR = 2.56 (P = 0.004); pooled all-cause mortality aHR = 1.88 (P &lt; 0.0001).",
    out2_title: "Predicted Hip Fracture Risk — Frozen Model C",
    m_cn_lbl: "Predicted Absolute Risk Probability (P)",
    gauge_lbl: "Predicted Risk Probability (P) vs. Referral Threshold",
    tripod_summary: "Click to Expand · Research Demo: UK ELSA External Validation (Step 1 → Step 2 Recalibration)",
    s1_lbl: "Step 1: Frozen CHARLS 6-yr Cox",
    s1_sub: "UK O/E = 0.63 (systematically overestimates)",
    s2_lbl: "Step 2: UK Baseline-Recalibrated 6-yr",
    tripod_note: "Linear predictor LP = <strong id='out_lp'></strong> (identical in Step 1 &amp; Step 2; only the scalar 6-yr baseline hazard H₀(6) updates from CHARLS to ELSA).",
    eq_summary: "Inspect Frozen Elastic-Net Model C Parameters & Baseline Hazards (TRIPOD Item 15a)",
    eq_desc: "All predictors are standardized using CHARLS ≥60 derivation means and SDs: z_j = (x_j − μ_j) / σ_j, LP = Σ β_j z_j (Elastic-Net α = 0.5; unpenalized Cox parameters are also archived in model/frozen_model_parameters.json). Cause-specific 6-year risk = 1 − exp[−H₀(6) · exp(LP)]. Competing-risk 6-year CIF integrates cause-specific hip fracture and all-cause death hazards across all unique CHARLS event times ≤ 6.0 years.",
    th_feat: "Feature", th_mean: "CHARLS Mean (μ)", th_sd: "CHARLS SD (σ)", th_b1: "Hip Fracture β (Std.)", th_b2: "Competing Death β (Std.)",
    opt_awgs: "AWGS 2019 (Asia: Grip <28/18 kg or Chair ≥12 s)",
    opt_ewgsop2: "EWGSOP2 (Europe: Grip <27/16 kg or Chair >15 s)",
    opt_female: "Female", opt_male: "Male",
    opt_rural: "Rural", opt_urban: "Urban",
    footer_txt: "Open-Source Reproducibility Package (MIT License) · Contains zero individual-level CHARLS or ELSA participant data · All predictions computed client-side from locked aggregate coefficients."
  },
  zh: {
    badge_proto: "科研复现与基层初筛原型",
    title: "老年髋部骨折风险分层原型工具：纵向实测身高下降 + 可能肌少症",
    subtitle: "零辐射床旁高危表型分流 + 冻结 Model C 髋部骨折风险评估原型（附 TRIPOD Type 3 跨国基线重校准核验演示）。全部运算均在您的本地浏览器完成，绝不上传任何患者隐私数据。",
    disclaimer: "<strong>重要方法学与临床免责声明：</strong>本工具为学术论文配套的可复现原型，仅用于科研透明核验、跨人群外部验证及基层初筛演示，<strong>并非获批医疗器械</strong>。因肌骨体测相对 12 项临床基础模型的增量 C-index 较为温和，且绝对风险受当地基线发病率影响（英国直接外推 Step 1 O/E = 0.63 → 仅更新基线后 Step 2 O/E = 0.94），在任何新人群用于个体绝对概率决策前均须完成本地基线重校准。",
    vig_label: "一键体验典型临床案例：",
    vig_high: "案例 1：74 岁女性（正常 BMI + 双重暴露）",
    vig_mod: "案例 2：69 岁女性（单纯可能肌少症）",
    vig_low: "案例 3：63 岁男性（双阴性低危对照）",
    sec1_title: "1. 纵向实测身高与肌功能体测（核心床旁初筛）",
    sec1_tag: "零辐射 · 3 分钟",
    lbl_guideline: "区域肌少症指南切点",
    lbl_sex: "性别",
    lbl_age: "年龄（岁，≥60）",
    lbl_bmi: "体质指数 BMI（kg/m²）",
    lbl_ht_prior: "既往实测身高（cm，如 4 年前）",
    lbl_ht_curr: "当前实测身高（cm）",
    lbl_ht_yrs: "两次测高间隔年数（年）",
    lbl_grip: "最大手握力（kg）",
    lbl_chair: "5 次椅子起坐耗时（秒）",
    lbl_unable: "无法独立完成 5 次起坐（直接判为 PS 阳性）",
    der_hl: "年化身高下降速率：",
    der_ps: "可能肌少症判定：",
    sec2_title: "2. 常规临床基线信息（纳入 Model C 联合计算）",
    lbl_chron: "6 种主要慢性病共病数量（0–6）",
    hint_chron: "高血压、糖尿病、恶性肿瘤、慢性肺病、心脏病、脑卒中",
    lbl_rural: "居住地",
    lbl_arthr: "关节炎 / 风湿",
    lbl_fall: "既往跌倒史",
    lbl_pain: "腰背痛 / 频繁躯体疼痛",
    lbl_sight: "视力不良",
    lbl_educ: "初中/中学及以上学历",
    lbl_married: "已婚 / 有伴侣",
    lbl_smoke: "当前吸烟",
    lbl_drink: "当前饮酒",
    sec3_title: "3. 转诊阈值设置与风险计算",
    lbl_thresh: "DXA 优先转诊风险阈值",
    hint_thresh: "决策曲线评估区间：2.0%–6.0%（基于 6 年评估窗；主临床参考阈值：4.0%）",
    btn_calc: "立即计算髋部骨折风险",
    btn_clear: "一键清空",
    out1_title: "核心输出一：零辐射床旁高危表型分流",
    out1_tag: "中英双队列证据",
    pheno_foot: "<strong>循证锚点：</strong>中英随机效应合并髋部骨折 aHR = 2.51（95% CI 1.73–3.66, P &lt; 0.0001, I² = 0.0%）；英国剔除已知骨松人群敏感性 aHR = 2.56（P = 0.004）；中英合并全因死亡 aHR = 1.88（P &lt; 0.0001）。",
    out2_title: "核心输出二：预测髋部骨折风险 — 冻结 Model C",
    m_cn_lbl: "预测绝对风险概率（P）",
    gauge_lbl: "预测风险概率（P）对比当前转诊阈值",
    tripod_summary: "点击展开 · 科研核验演示：英国 ELSA 外部验证与 Step 1 → Step 2 基线重校准",
    s1_lbl: "Step 1：冻结中国原模型 6 年 Cox",
    s1_sub: "英国 O/E = 0.63（系统性高估）",
    s2_lbl: "Step 2：英国基线重校准 6 年 Cox",
    tripod_note: "线性预测子 LP = <strong id='out_lp'></strong>（Step 1 与 Step 2 回归权重完全冻结一致，仅将 6 年标量基线风险 H₀(6) 由 CHARLS 更新为 ELSA）。",
    eq_summary: "展开查看冻结弹性网 Model C 全部参数与基线风险（TRIPOD 第 15a 条透明参数表）",
    eq_desc: "所有预测因子均按 CHARLS ≥60 岁训练集均值与标准差标准化：z_j = (x_j − μ_j) / σ_j，LP = Σ β_j z_j（主模型为弹性网 α = 0.5；无惩罚 Cox 对照系数同步归档于 model/frozen_model_parameters.json）。原因特异性 6 年风险 = 1 − exp[−H₀(6)·exp(LP)]；竞争风险 6 年 CIF 对 CHARLS 6 年内全部事件节点同步积分扣除全因死亡竞争风险。",
    th_feat: "预测变量", th_mean: "CHARLS 均值 (μ)", th_sd: "CHARLS 标准差 (σ)", th_b1: "髋部骨折 β（标准化）", th_b2: "竞争死亡 β（标准化）",
    opt_awgs: "AWGS 2019（亚洲标准：握力 <28/18 kg 或起坐 ≥12 秒）",
    opt_ewgsop2: "EWGSOP2（欧洲标准：握力 <27/16 kg 或起坐 >15 秒）",
    opt_female: "女性", opt_male: "男性",
    opt_rural: "农村", opt_urban: "城镇",
    footer_txt: "开源科研复现包（MIT 许可）· 不含任何 CHARLS 或 ELSA 个人隐私数据 · 所有计算均在本地浏览器基于锁定汇总系数实时完成。"
  }
};

let currentLang = "en";

function setLang(lang) {
  currentLang = lang;
  document.getElementById("btn-en").classList.toggle("active", lang === "en");
  document.getElementById("btn-zh").classList.toggle("active", lang === "zh");
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const k = el.getAttribute("data-i18n");
    if (I18N[lang][k]) el.innerHTML = I18N[lang][k];
  });
  ["opt_awgs","opt_ewgsop2","opt_female","opt_male","opt_rural","opt_urban"].forEach(id => {
    const el = document.getElementById(id);
    if (el && I18N[lang][id]) el.textContent = I18N[lang][id];
  });
  updateAll();
}

function setActiveVignette(kind) {
  ["high", "mod", "low"].forEach(k => {
    const el = document.getElementById("vig_" + k);
    if (el) el.classList.toggle("active-vig", k === kind);
  });
}

function clearAllInputs() {
  setActiveVignette(null);
  ["age","bmi","base_ht","curr_ht","ht_years","n_chron","grip_max","chair_sec"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = "";
  });
  ["educ_hi","married","arthr","fall_bl","pain","sight_poor","smoke","drink","unable_chair"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.checked = false;
  });
  updateAll();
  const ageEl = document.getElementById("age");
  if (ageEl && typeof ageEl.focus === "function") ageEl.focus();
}

function loadVignette(kind) {
  const presets = {
    high: { age:74, female:"1", rural:"1", educ_hi:false, married:false, bmi:21.2, base_ht:156.0, curr_ht:153.0, ht_years:4.0, n_chron:2, arthr:true, fall_bl:true, pain:true, sight_poor:true, smoke:false, drink:false, grip_max:14.5, chair_sec:15.2, unable_chair:false },
    mod:  { age:69, female:"1", rural:"0", educ_hi:true,  married:true,  bmi:23.5, base_ht:159.0, curr_ht:158.4, ht_years:4.0, n_chron:1, arthr:true, fall_bl:false, pain:true, sight_poor:false, smoke:false, drink:false, grip_max:17.0, chair_sec:12.8, unable_chair:false },
    low:  { age:63, female:"0", rural:"0", educ_hi:true,  married:true,  bmi:24.8, base_ht:170.0, curr_ht:169.8, ht_years:4.0, n_chron:0, arthr:false, fall_bl:false, pain:false, sight_poor:false, smoke:false, drink:false, grip_max:36.0, chair_sec:8.2, unable_chair:false }
  };
  const p = presets[kind];
  if (!p) return;
  setActiveVignette(kind);
  document.getElementById("age").value = p.age;
  document.getElementById("female").value = p.female;
  document.getElementById("rural").value = p.rural;
  document.getElementById("bmi").value = p.bmi;
  document.getElementById("base_ht").value = p.base_ht;
  document.getElementById("curr_ht").value = p.curr_ht;
  document.getElementById("ht_years").value = p.ht_years;
  document.getElementById("n_chron").value = p.n_chron;
  document.getElementById("grip_max").value = p.grip_max;
  document.getElementById("chair_sec").value = p.chair_sec;
  ["educ_hi","married","arthr","fall_bl","pain","sight_poor","smoke","drink","unable_chair"].forEach(id => {
    document.getElementById(id).checked = p[id];
  });
  updateAll();
}

function interpPercentile(lp, qMap) {
  const pts = Object.keys(qMap).map(Number).sort((a,b) => a - b);
  if (lp <= qMap[String(pts[0])]) return 1;
  if (lp >= qMap[String(pts[pts.length - 1])]) return 99;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i], p1 = pts[i + 1];
    const v0 = qMap[String(p0)], v1 = qMap[String(p1)];
    if (lp >= v0 && lp <= v1) {
      if (v1 === v0) return Math.round((p0 + p1) / 2);
      return Math.round(p0 + (p1 - p0) * (lp - v0) / (v1 - v0));
    }
  }
  return 50;
}

function computeModel(inputs, modelKey) {
  const m = FROZEN_PARAMS.models[modelKey];
  let lp1 = 0.0, lp2 = 0.0;
  for (const c of m.features) {
    const raw = (inputs[c] === null || Number.isNaN(inputs[c])) ? m.train_medians[c] : inputs[c];
    const z = (raw - m.train_means[c]) / m.train_sds[c];
    lp1 += z * m.beta_hip_standardized[c];
    lp2 += z * m.beta_death_standardized[c];
  }
  const e1 = Math.exp(Math.max(-10.0, Math.min(10.0, lp1)));
  const e2 = Math.exp(Math.max(-10.0, Math.min(10.0, lp2)));
  const h0_cn = m.baseline_hazards.H0_charls_6yr_cause_specific;
  const h0_uk6 = m.baseline_hazards.H0_elsa_6yr_recalibrated_cause_specific;
  const h0_uk10 = m.baseline_hazards.H0_elsa_10yr_recalibrated_cause_specific;

  const p6_charls_cs = 1.0 - Math.exp(-h0_cn * e1);
  const p6_elsa_s2 = 1.0 - Math.exp(-h0_uk6 * e1);
  const p10_elsa_s2 = 1.0 - Math.exp(-h0_uk10 * e1);

  let H1 = 0.0, H2 = 0.0, cif1 = 0.0;
  for (const step of m.charls_6yr_cr_baseline_steps_dh1_dh2) {
    const dh0_1 = step[0], dh0_2 = step[1];
    const dh1 = dh0_1 * e1;
    const dh2 = dh0_2 * e2;
    if (dh0_1 > 0) cif1 += Math.exp(-(H1 + H2)) * dh1;
    H1 += dh1;
    H2 += dh2;
  }
  const pctCN = interpPercentile(lp1, m.lp_quantiles.charls_age60);
  const isTop20CN = lp1 >= m.lp_quantiles.charls_age60["80"];
  const isTop20UK = lp1 >= m.lp_quantiles.elsa_w4_awgs["80"];
  return {
    lp1, lp2,
    p6_charls_cif_pct: 100.0 * Math.min(1.0, Math.max(0.0, cif1)),
    p6_charls_cs_pct: 100.0 * p6_charls_cs,
    p6_elsa_step2_pct: 100.0 * p6_elsa_s2,
    p10_elsa_step2_pct: 100.0 * p10_elsa_s2,
    pctCN, isTop20CN, isTop20UK
  };
}

function renderCoefTable(modelKey) {
  const m = FROZEN_PARAMS.models[modelKey];
  document.getElementById("h0_summary").textContent =
    `H₀_CHARLS(6 yr) = ${m.baseline_hazards.H0_charls_6yr_cause_specific.toFixed(6)}  |  ` +
    `H₀_ELSA_Recalibrated(6 yr) = ${m.baseline_hazards.H0_elsa_6yr_recalibrated_cause_specific.toFixed(6)}  |  ` +
    `H₀_ELSA_Recalibrated(10 yr) = ${m.baseline_hazards.H0_elsa_10yr_recalibrated_cause_specific.toFixed(6)}`;
  const tbody = document.getElementById("coef_tbody");
  tbody.innerHTML = m.features.map(c => `
    <tr>
      <td><code>${c}</code></td>
      <td class="num">${m.train_means[c].toFixed(4)}</td>
      <td class="num">${m.train_sds[c].toFixed(4)}</td>
      <td class="num">${m.beta_hip_standardized[c].toFixed(5)}</td>
      <td class="num">${m.beta_death_standardized[c].toFixed(5)}</td>
    </tr>
  `).join("");
}

function updateAll() {
  const zh = currentLang === "zh";
  const guideline = document.getElementById("guideline").value;
  const female = parseFloat(document.getElementById("female").value);
  const age = parseFloat(document.getElementById("age").value);
  const bmi = parseFloat(document.getElementById("bmi").value);
  const base_ht = parseFloat(document.getElementById("base_ht").value);
  const curr_ht = parseFloat(document.getElementById("curr_ht").value);
  const ht_years_raw = parseFloat(document.getElementById("ht_years").value);
  const ht_years = (!Number.isNaN(ht_years_raw) && ht_years_raw >= 0.5) ? ht_years_raw : 4.0;
  const grip_max = parseFloat(document.getElementById("grip_max").value);
  const chair_sec = parseFloat(document.getElementById("chair_sec").value);
  const unable_chair = document.getElementById("unable_chair").checked;

  const thresh = parseFloat(document.getElementById("thresh").value);
  document.getElementById("thresh_val").textContent = `${thresh.toFixed(1)}%`;
  const modelKey = "enet_model_c";

  // Graceful empty state when core measurements have been cleared
  const coreMissing = Number.isNaN(age) || Number.isNaN(bmi) || Number.isNaN(base_ht) || Number.isNaN(curr_ht) || (Number.isNaN(grip_max) && Number.isNaN(chair_sec) && !unable_chair);
  if (coreMissing) {
    document.getElementById("out_hl_rate").textContent = "—";
    document.getElementById("out_hl_flag").textContent = zh ? "待输入" : "Pending";
    document.getElementById("out_ps_flag").textContent = "—";
    const pBox = document.getElementById("pheno_box");
    pBox.className = "phenotype-box pheno-empty";
    document.getElementById("pheno_name").textContent = zh ? "等待输入患者信息" : "Awaiting Patient Inputs";
    document.getElementById("pheno_pill").textContent = zh ? "待评估" : "PENDING";
    document.getElementById("pheno_desc").textContent = zh
      ? "请在左侧输入年龄、BMI、既往与当前实测身高以及握力/5 次起坐时间，再点击「立即计算髋部骨折风险」（或点击上方示例病例一键体验）。"
      : "Enter age, BMI, prior & current measured height, and grip strength / 5-chair stand time on the left, then click Calculate (or choose an illustrative case above).";
    document.getElementById("bmi_alert").style.display = "none";
    document.getElementById("val_cn_cif").textContent = "—";
    document.getElementById("sub_cn_pct").textContent = zh ? "填完左侧关键指标后自动生成风险评估" : "Complete key inputs on the left to estimate risk";
    const tierEl = document.getElementById("cn_tier_badge");
    tierEl.textContent = zh ? "待计算" : "Pending";
    tierEl.className = "metric-tier-badge";
    document.getElementById("gauge_marker").style.display = "none";
    document.getElementById("gauge_thresh").style.left = `${Math.min(100, Math.max(0, (thresh / 15.0) * 100))}%`;
    document.getElementById("gauge_text").textContent = zh ? `当前阈值 ${thresh.toFixed(1)}%` : `Threshold ${thresh.toFixed(1)}%`;
    const vBox = document.getElementById("triage_verdict");
    vBox.className = "triage-verdict verdict-empty";
    vBox.textContent = zh ? "尚未输入完整指标，请填写年龄、BMI、两次身高及肌力体测数据。" : "Incomplete inputs: please enter age, BMI, heights, and grip or chair-stand values.";
    document.getElementById("val_step1").textContent = "—";
    document.getElementById("val_step2").textContent = "—";
    document.getElementById("sub_uk_10").textContent = "—";
    const lpEl = document.getElementById("out_lp");
    if (lpEl) lpEl.textContent = "—";
    renderCoefTable(modelKey);
    return;
  }
  document.getElementById("gauge_marker").style.display = "block";

  const hl_slope = (base_ht - curr_ht) / ht_years;
  const hl_05 = hl_slope >= 0.5 ? 1.0 : 0.0;

  let low_grip = false, slow_chair = false;
  if (guideline === "awgs") {
    low_grip = !Number.isNaN(grip_max) && (female === 1 ? grip_max < 18.0 : grip_max < 28.0);
    slow_chair = unable_chair || (!Number.isNaN(chair_sec) && chair_sec >= 12.0);
  } else {
    low_grip = !Number.isNaN(grip_max) && (female === 1 ? grip_max < 16.0 : grip_max < 27.0);
    slow_chair = unable_chair || (!Number.isNaN(chair_sec) && chair_sec > 15.0);
  }
  const ps = (low_grip || slow_chair) ? 1.0 : 0.0;
  const g_both = (hl_05 === 1.0 && ps === 1.0) ? 1.0 : 0.0;

  document.getElementById("out_hl_rate").textContent = `${hl_slope.toFixed(2)} cm/${zh ? "年" : "yr"}`;
  document.getElementById("out_hl_flag").textContent = hl_05 ? (zh ? "HL 阳性 ≥0.5" : "HL Positive ≥0.5") : (zh ? "HL 阴性" : "HL Negative");
  document.getElementById("out_ps_flag").textContent = ps ? (zh ? "PS 阳性" : "PS Positive") : (zh ? "PS 阴性" : "PS Negative");

  // Update Phenotype Triage Box
  const pBox = document.getElementById("pheno_box");
  const pName = document.getElementById("pheno_name");
  const pPill = document.getElementById("pheno_pill");
  const pDesc = document.getElementById("pheno_desc");
  const bmiAlert = document.getElementById("bmi_alert");
  pBox.className = "phenotype-box";

  if (g_both === 1.0) {
    pBox.classList.add("pheno-both");
    pName.textContent = zh ? "双重暴露（纵向身高下降 + 可能肌少症）" : "Both (Height Loss + Possible Sarcopenia)";
    pPill.textContent = zh ? "高危优先转诊表型" : "HIGH-RISK PHENOTYPE";
    pDesc.textContent = zh
      ? "同时命中 4 年期身高下降（≥0.5 cm/年）与可能肌少症。中英双队列合并髋部骨折风险升高至 2.51 倍（中国 2.62 倍、英国 2.36 倍，粗发病率约 12.2/千人年）。建议列为基层优先对象，转诊行 DXA 骨密度 / 椎体骨折评估（VFA）并同步启动肌力与防跌倒干预。"
      : "Meets both longitudinal height loss (≥0.5 cm/yr) and possible sarcopenia. Associated with a 2.51-fold pooled hip fracture hazard across China and the UK (crude incidence ~12.2/1,000 person-years). Recommend prioritizing for DXA / vertebral fracture assessment (VFA) and combined bone-muscle intervention.";
    bmiAlert.style.display = "block";
    if (bmi < 24.0) {
      bmiAlert.innerHTML = zh
        ? `<strong>中国非超重（BMI ${bmi.toFixed(1)} &lt; 24.0 kg/m²）高危警示：</strong>在 CHARLS 亚组中，非超重双重暴露老人髋部骨折风险跃升至 <strong>aHR = 4.02</strong>（其中正常体重 18.5–&lt;24.0 达 <strong>aHR = 4.21</strong>，交互 P = 0.003）。`
        : `<strong>Non-Overweight Amplifier (BMI ${bmi.toFixed(1)} &lt; 24.0 kg/m²):</strong> In CHARLS, non-overweight older adults with this dual phenotype carried a <strong>4.02-fold</strong> hip fracture hazard (normal BMI 18.5–&lt;24.0: <strong>aHR = 4.21</strong>; P for interaction = 0.003).`;
    } else {
      bmiAlert.innerHTML = zh
        ? `<strong>超重/肥胖体型提示（BMI ${bmi.toFixed(1)} ≥ 24.0 kg/m²）：</strong>高 BMI 并非保护屏障——英国高 BMI 队列（ELSA）证实 BMI ≥ 25.0 kg/m² 合并双重暴露者髋部骨折风险仍高达 <strong>aHR = 2.64（P = 0.009）</strong>。`
        : `<strong>Higher-BMI Complementary Evidence (BMI ${bmi.toFixed(1)} ≥ 24.0 kg/m²):</strong> Higher BMI does not exclude osteosarcopenic fragility — in UK ELSA, adults with BMI ≥ 25.0 kg/m² and both exposures still had <strong>aHR = 2.64 (P = 0.009)</strong>.`;
    }
  } else if (ps === 1.0 || hl_05 === 1.0) {
    pBox.classList.add("pheno-single");
    bmiAlert.style.display = "none";
    if (ps === 1.0) {
      pName.textContent = zh ? "单纯可能肌少症（PS 阳性，身高稳定）" : "Possible Sarcopenia Only (PS+, HL−)";
      pPill.textContent = zh ? "中危 · 关注肌力与失能" : "INTERMEDIATE · MUSCLE FOCUS";
      pDesc.textContent = zh
        ? "单暴露组髋部骨折风险呈温和趋势（中国 aHR = 1.30，英国 aHR = 1.49，95% CI 跨过 1），但可能肌少症独立升高 6 项 ADL 失能（1.38 倍）与全因死亡（1.73 倍）风险。建议加强抗阻锻炼与营养干预，并持续追踪身高变化。"
        : "Isolated possible sarcopenia showed a modest non-significant hip fracture estimate (China aHR = 1.30; UK aHR = 1.49), but significantly elevated ADL disability (aHR = 1.38) and all-cause mortality (aHR = 1.73). Recommend resistance training, nutritional support, and longitudinal height monitoring.";
    } else {
      pName.textContent = zh ? "单纯身高下降（HL 阳性，肌力正常）" : "Height Loss Only (HL+, PS−)";
      pPill.textContent = zh ? "中危 · 随访脊柱与肌力" : "INTERMEDIATE · MONITOR";
      pDesc.textContent = zh
        ? "单纯身高下降在完整调整后髋部骨折风险呈温和趋势（中国 aHR = 1.30，英国 aHR = 1.28，未达显著）。建议排查腰背痛与骨松危险因素，并定期复测握力/起坐，警惕进展为双重暴露。"
        : "Isolated height loss showed a modest non-significant hip fracture estimate after full adjustment (China aHR = 1.30; UK aHR = 1.28). Recommend evaluating osteoporosis risk factors and monitoring muscle strength to detect progression to dual exposure.";
    }
  } else {
    pBox.classList.add("pheno-neither");
    bmiAlert.style.display = "none";
    pName.textContent = zh ? "双阴性对照（无明显身高下降且无可能肌少症）" : "Neither (Reference Phenotype)";
    pPill.textContent = zh ? "常规基线风险" : "REFERENCE RISK";
    pDesc.textContent = zh
      ? "未命中纵向身高下降或可能肌少症警示线（双队列基准发病率约 3.9/千人年）。可按常规老年健康管理随访，但仍需结合年龄、既往骨折史及其他临床危险因素综合判断。"
      : "Neither longitudinal height loss nor possible sarcopenia criteria are met (reference incidence ~3.9/1,000 person-years in CHARLS). Routine age-appropriate preventive follow-up is suggested alongside standard clinical fracture risk factors.";
  }

  // Model C Inputs (20 harmonized predictors)
  const inputs = {
    age, female,
    rural: parseFloat(document.getElementById("rural").value),
    educ_hi: document.getElementById("educ_hi").checked ? 1.0 : 0.0,
    married: document.getElementById("married").checked ? 1.0 : 0.0,
    bmi, base_ht,
    n_chron: parseFloat(document.getElementById("n_chron").value) || 0.0,
    arthr: document.getElementById("arthr").checked ? 1.0 : 0.0,
    fall_bl: document.getElementById("fall_bl").checked ? 1.0 : 0.0,
    pain: document.getElementById("pain").checked ? 1.0 : 0.0,
    sight_poor: document.getElementById("sight_poor").checked ? 1.0 : 0.0,
    smoke: document.getElementById("smoke").checked ? 1.0 : 0.0,
    drink: document.getElementById("drink").checked ? 1.0 : 0.0,
    grip_max, chair_sec, ps, hl_slope, hl_05, g_both
  };

  const res = computeModel(inputs, modelKey);
  document.getElementById("val_cn_cif").textContent = `${res.p6_charls_cif_pct.toFixed(1)}%`;
  const topTag = res.isTop20CN ? (zh ? "高危前 20%" : "Top 20% High-Risk") : (zh ? "后 80% 常规层" : "Bottom 80%");
  document.getElementById("sub_cn_pct").textContent = zh
    ? `6 年竞争风险绝对概率（CHARLS 中位随访期）| 内部 O/E = 0.98 | 第 ${res.pctCN} 百分位`
    : `6-yr competing-risk CIF (CHARLS median follow-up) | O/E = 0.98 | ${res.pctCN}th percentile`;
  const tierEl = document.getElementById("cn_tier_badge");
  tierEl.textContent = topTag;
  tierEl.className = "metric-tier-badge " + (res.isTop20CN ? "tier-high" : "tier-std");

  document.getElementById("sub_uk_10").textContent = zh
    ? `UK O/E = 0.94 | 10 年估算：${res.p10_elsa_step2_pct.toFixed(1)}%`
    : `UK O/E = 0.94 | 10-yr: ${res.p10_elsa_step2_pct.toFixed(1)}%`;

  document.getElementById("val_step1").textContent = `${res.p6_charls_cs_pct.toFixed(1)}%`;
  document.getElementById("val_step2").textContent = `${res.p6_elsa_step2_pct.toFixed(1)}%`;
  const lpEl = document.getElementById("out_lp");
  if (lpEl) lpEl.textContent = res.lp1.toFixed(3);

  // Gauge bar (0% to 15% scale)
  const cap = 15.0;
  const posVal = Math.min(100, Math.max(0, (res.p6_charls_cif_pct / cap) * 100));
  const posThr = Math.min(100, Math.max(0, (thresh / cap) * 100));
  document.getElementById("gauge_marker").style.left = `${posVal}%`;
  document.getElementById("gauge_thresh").style.left = `${posThr}%`;
  document.getElementById("gauge_text").textContent = zh
    ? `${res.p6_charls_cif_pct.toFixed(1)}% vs ${thresh.toFixed(1)}% 阈值`
    : `${res.p6_charls_cif_pct.toFixed(1)}% vs ${thresh.toFixed(1)}% threshold`;

  const vBox = document.getElementById("triage_verdict");
  if (res.p6_charls_cif_pct >= thresh) {
    vBox.className = "triage-verdict verdict-refer";
    vBox.textContent = zh
      ? `高于所选 ${thresh.toFixed(1)}% 转诊阈值（预测概率 P = ${res.p6_charls_cif_pct.toFixed(1)}%）：符合优先转诊 DXA 骨密度与防骨折综合评估参考指征。`
      : `Above selected ${thresh.toFixed(1)}% referral threshold (predicted P = ${res.p6_charls_cif_pct.toFixed(1)}%): meets illustrative threshold for prioritized DXA bone density & fracture-prevention referral.`;
  } else {
    vBox.className = "triage-verdict verdict-watch";
    vBox.textContent = zh
      ? `低于所选 ${thresh.toFixed(1)}% 转诊阈值（预测概率 P = ${res.p6_charls_cif_pct.toFixed(1)}%）：暂不触发优先 DXA 转诊，建议常规随访管理。`
      : `Below selected ${thresh.toFixed(1)}% referral threshold (predicted P = ${res.p6_charls_cif_pct.toFixed(1)}%): below illustrative referral cutoff; continue routine age-appropriate follow-up.`;
  }

  renderCoefTable(modelKey);
}

function calculateAndHighlight() {
  updateAll();
  const card = document.getElementById("prob_card");
  if (card) {
    card.classList.remove("flash-result");
    void card.offsetWidth;
    card.classList.add("flash-result");
    if (window.innerWidth < 960 && typeof card.scrollIntoView === "function") {
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }
}

// Clear preset highlight when user manually edits any patient input
["age","female","rural","bmi","base_ht","curr_ht","ht_years","n_chron","grip_max","chair_sec",
 "educ_hi","married","arthr","fall_bl","pain","sight_poor","smoke","drink","unable_chair"].forEach(id => {
  const el = document.getElementById(id);
  if (el) {
    el.addEventListener("input", () => setActiveVignette(null));
    el.addEventListener("change", () => setActiveVignette(null));
  }
});

// Initialize on load
updateAll();
</script>
</body>
</html>
"""

html_out = HTML_TEMPLATE.replace("__FROZEN_PARAMS_JSON__", params_js)
with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_out)
print(f"Built standalone zero-dependency index.html: {OUT_HTML} ({os.path.getsize(OUT_HTML):,} bytes)")
