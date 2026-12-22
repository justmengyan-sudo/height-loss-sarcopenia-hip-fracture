# Height Loss, Possible Sarcopenia, and Hip Fracture Analysis Code (CHARLS and ELSA)

[![TRIPOD](https://img.shields.io/badge/Reporting-TRIPOD%20Type%203%20%26%20STROBE-1e4268.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12.9-2b5c8f.svg)]()

This repository provides the statistical analysis code, frozen prediction model parameters (**TRIPOD Item 15a**), and an offline interactive web prototype for evaluating longitudinal measured height loss and possible/probable sarcopenia in relation to incident hip fracture across **CHARLS (China)** and **ELSA (UK)**.

---

## Interactive Web Prototype (Zero Installation, Client-Side Only)

- **Local Offline Use:** Download this repository and open [`index.html`](index.html) in any modern browser (Chrome, Edge, Safari, Firefox).
- **Online Use (GitHub Pages):** Once GitHub Pages is enabled (`Settings → Pages → Branch: main / root`), the bilingual (**English / 中文**) prototype is accessible at:
  `https://<your-github-username>.github.io/<your-repository-name>/`

### Included Components
1. **Exposure Classification Module:** Classifies 4-year annualized measured height loss (`≥0.5 cm/year`) combined with region-specific possible/probable sarcopenia (`AWGS 2019` or `EWGSOP2`) into the four joint exposure strata.
2. **Frozen Model C 6-Year Risk Estimator:** Implements the frozen CHARLS Elastic-Net (`α = 0.5`) and Cause-Specific Cox Model C equations (`model/frozen_model_parameters.json`) with exact 6-year competing-risk cumulative incidence integration.
3. **Two-Step External Recalibration Demonstration:** Displays both uncalibrated frozen cause-specific predictions (**Step 1**) and baseline-hazard recalibrated predictions with fixed regression coefficients (**Step 2**).

> **Intended Use & Clinical Disclaimer:** Provided strictly for academic reproducibility, external validation, and research illustration — **not** a certified medical device. Local baseline-hazard recalibration (`recalibration-in-the-large`) is required before applying absolute risk estimates to new populations. All computations run locally in the browser; no individual data are collected or transmitted.

---

## Repository Structure

```text
├── index.html                           # Zero-dependency bilingual (EN/ZH) web prototype
├── model/
│   ├── frozen_model_parameters.json     # Frozen coefficients, scaling parameters & baseline hazards (TRIPOD 15a)
│   ├── export_frozen_model.py           # Exports frozen model parameters from cohort data
│   └── build_web_app.py                 # Compiles frozen JSON into standalone index.html
├── scripts/
│   ├── charls/                          # CHARLS 2011–2023 cohort construction, primary/secondary survival models, sensitivity analyses, internal validation & figure/panel export
│   └── elsa/                            # ELSA 2004–2024 cohort construction, external replication, sensitivity analyses, meta-analysis & TRIPOD Type 3 external validation
├── requirements.txt                     # Python 3.12.9 package dependencies
├── LICENSE                              # MIT License
└── README.md
```

---

## Analysis Pipeline

1. **Discovery Cohort (`scripts/charls/`):** Run `run_all.ps1` (or scripts `01`–`11` sequentially) for cohort cleaning, cause-specific Cox and Fine–Gray competing-risk regression, secondary outcomes and cumulative exposure analyses, subgroup and sensitivity analyses (including survival multiple imputation, discrete-time CLogLog, and survey-weighted models), internal cross-validation / TreeSHAP, biostatistical robustness checks, and figure export.
2. **External Validation (`scripts/elsa/`):** Run `run_elsa_validation.ps1` (or scripts `01`–`04` sequentially) for ELSA Wave 2–11 cohort construction, primary/secondary replication, sensitivity analyses, random-effects meta-analysis, and TRIPOD Type 3 frozen-equation transport and two-step recalibration.
3. **Frozen Model & Web Prototype (`model/`):** Run `export_frozen_model.py` followed by `build_web_app.py` to regenerate `frozen_model_parameters.json` and `index.html`.

---

## Data Governance & Access

In compliance with CHARLS and UK Data Service End User Licence (EUL) agreements, **this repository contains zero individual-level participant data**. Qualified researchers may apply directly to the official repositories:

- **CHARLS (China Health and Retirement Longitudinal Study):** https://charls.pku.edu.cn/
- **ELSA (English Longitudinal Study of Ageing, UK Data Service SN 5050):** https://ukdataservice.ac.uk/

---

## Software Environment

```bash
pip install -r requirements.txt
```

Tested with **Python 3.12.9** (`numpy`, `pandas`, `scipy`, `lifelines`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `openpyxl`, `python-pptx`).
